# ProfileLens

ProfileLens ranks GPU kernels by execution time in PyTorch, vLLM, and SGLang
workloads. It collects GPU HW counters for the top kernels and compares their
performance with measured compute and bandwidth limits on AMD GPUs.

## Install

Use Python 3.10+ in your workload environment. Live profiling requires Linux
x86-64, ROCm, and a supported AMD GPU. Install the ProfileLens wheel or run
`python -m pip install -e .` from this checkout.

## Profile a workload

Place the profiling window around the part of your workload you want to
measure. ProfileLens analyzes the GPU kernels that run inside that window.

### Examples of what you can profile

**A full model forward pass.** Wrap the call to the model in `torch.profiler`.

```python
model_id = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
model = load_model(model_id, ...)
...
with torch.profiler.profile(record_shapes=True) as prof:
    output = model(**inputs)

prof.export_chrome_trace(trace_path)
```

**A single model block.** Here the window covers the input projections,
FlashAttention, and the output projection.

```python
with torch.profiler.profile(record_shapes=True) as prof:
    q, k, v = project_qkv(hidden_states)
    context = flash_attn_func(q, k, v, causal=True)
    output = out_proj(context.flatten(2))

prof.export_chrome_trace(trace_path)
```

**A set of framework operators (e.g., PyTorch, vLLM, SGLang).** Use your
framework's profiling API with trace export enabled. This window captures
the operators that run during prefill and decode.

```python
engine.start_profile()
outputs = engine.generate(prompts, sampling_params)
engine.stop_profile()
```

### Run ProfileLens

```bash
profilelens full-analysis -- python workload.py
```

Open **`./profilelens_run/report.html`**. ProfileLens also writes
`REPORT.md` and `report.json`, regardless of the terminal format.

### How it works

```text
Pass 1   Workload profiling window
           |-- Torch trace -> Perfetto -> top K kernels by GPU time
           |-- PyTorch / framework hooks -> shapes, data types, graph launches
           v
         Select GPU HW counters for the top kernels and their data types
           |
           v
Pass 2   rocprofv3 replay (Torch tracing off)
           |-- Kernel filter (--kernel-include-regex) + counters (--pmc)
           |-- Profiler start/stop -> ROCTx counter ranges
           v
         Kernel report = original trace timing + counters per dispatch
```

ProfileLens sums GPU time across ranks for each active recording cycle.
The top K kernels from all cycles share one counter pass.

## How to read the results

| Report field | What it shows |
|---|---|
| GPU time and share | From the Torch trace, before HW counter collection |
| Compute and bandwidth | Estimated rates from replay counters and original kernel times |
| Utilization | Estimated rate divided by the peak measured with `rocprof-compute` |
| Headroom | Modeled gap to the limiting compute or bandwidth peak |
| Priority | Original GPU time share × headroom. A 20% share and 50% headroom give 10% priority |

Priority helps choose what to investigate. It does not predict a speedup.

**Counters.** ProfileLens selects compatible matrix, HBM traffic, and cache
counters. FP8 E4M3 and E5M2, for example, share the F8 matrix counter.
`--counters` overrides `--dtypes`. See `dtype_resolution.json` for input types
and [metrics.py](profilelens/profile/metrics.py) for unit conversions.

**Multi-GPU runs.** ProfileLens supports multi-GPU runs and collects counters
from all participating GPUs across all ranks.

**Output**

```text
report.html          Self-contained HTML report
REPORT.md            Markdown report
roofline.png         Roofline chart
report.json          Machine-readable report
analysis.json        Torch trace analysis
trace-*/             Torch trace output paths and metadata
profile/             Raw per-GPU HW counters and metadata
```

With one worker and multiple cycles, each cycle gets its own report directory.
Use a new `--output-dir` to keep the entire run.

## Optional settings

Place optional flags before `--`, as in
`profilelens full-analysis --top-k 5 -- python workload.py`.

| Option | Default | Description |
|---|---|---|
| `--top-k` | `10` | Kernels per cycle by total GPU time |
| `--sample-dispatches` | `0` (all) | Samples per kernel. Multiple cycles use all dispatches |
| `--dtypes` | No hints | Data type hints, e.g. `BF16,FP8` |
| `--counters` | Automatic | Explicit one-pass list, e.g. `GRBM_COUNT,SQ_WAVES` |
| `--run-roofline` / `--no-roofline` | Enabled | Use cached peaks or measure them if missing |
| `--refresh-roofline` | Off | Remeasure cached peaks |
| `--output-dir` | `./profilelens_run` | Results directory, e.g. `./run-2` |
| `--output` / `-o` | `rich` | Terminal format only (`rich`, `json`, `markdown`) |
| `--workload-timeout` | `0` (unlimited) | Seconds per run |
| `--workload-idle-timeout` | `1800` | Idle limit in seconds (`0` disables) |

## Other workflows

### Orchestrate with Magpie

[Magpie](https://github.com/AMD-AGI/Magpie) can orchestrate your local vLLM
or SGLang benchmark or workload, including launch and replay. To enable
ProfileLens, set `benchmark.profiler.profilelens.enabled` to `true` in your
Magpie configuration.

```yaml
benchmark:
  run_mode: local
  profiler:
    profilelens:
      enabled: true
```

ProfileLens sets up framework hooks before the first launch. It uses the Torch
trace and hook data to select kernels and counters, collects GPU HW counters
during replay, and generates the kernel report.

### Run ProfileLens directly

With `full-analysis`, ProfileLens launches both passes and generates the
report independently.

```bash
profilelens full-analysis -- python workload.py

# Reuse the ranking from a previous run
profilelens profile --from-analysis ./profilelens_run/analysis.json \
    --output-dir ./replay -- python workload.py

# Profile a kernel by name
profilelens profile --kernel-names my_kernel --output-dir ./kernel -- python workload.py

# Query an exported Torch trace with Perfetto
profilelens analyze trace.json
profilelens tables trace.json
profilelens schema trace.json slice
profilelens query trace.json "select count(*) as slices from slice"
```

## Automatic profiler setup

ProfileLens requires **ROCprofiler-SDK 1.4.1+** to collect GPU HW counters.
It automatically checks the SDK version and uses pip to install AMD's
[rocm-sdk-core](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-core/)
and [rocm-profiler](https://stable.repo.amd.com/rocm/core/whl-next/rocm-profiler/)
wheels when needed.

### Optional setup commands

```bash
python -m profilelens.profile.install_rocprof_sdk  # Install or update now (normally on demand)
profilelens setup-roofline --measure --device 0   # Measure peaks now (normally on first use)
profilelens served trace-processor                # Check for Perfetto (auto-download on first use)
```

## License

ProfileLens is licensed under the MIT License. See [`LICENSE.TXT`](LICENSE.TXT).
Runtime-downloaded third-party material is documented in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Contact

Maintained by Hari Thangirala — [@hthangirala](https://github.com/hthangirala) · hari.thangirala@amd.com

[Report a bug or request a feature](https://github.com/AMD-AGI/ProfileLens/issues).
