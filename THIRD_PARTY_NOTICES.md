# Third-Party Notices

ProfileLens uses Python dependencies declared in `pyproject.toml`. These
packages retain their own licenses and notices.

## AMD profiling tools

For live measurements, [the setup helper](profilelens/profile/install_rocprof_sdk.py)
uses pip to install tools from AMD's stable wheel index when needed.

| AMD distribution | Component used by ProfileLens |
|---|---|
| [rocm-sdk-core](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-core/) | [ROCprofiler-SDK](https://github.com/ROCm/rocm-systems/tree/develop/projects/rocprofiler-sdk), including rocprofv3, rocprofv3-avail and ROCTx |
| [rocm-profiler](https://stable.repo.amd.com/rocm/core/whl-next/rocm-profiler/) | [ROCprofiler Compute](https://github.com/ROCm/rocm-systems/tree/develop/projects/rocprofiler-compute) roofline benchmark and HIP utilities |

The AMD wheels install separately in the user's cache with their own licenses
and notices. The ProfileLens distribution includes no AMD profiler binaries.
