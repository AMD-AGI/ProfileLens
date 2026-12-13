# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Perfetto trace processor wrapper."""

from __future__ import annotations

import gzip
import logging
import re
import subprocess
import sys
import zlib
import os
import time
import warnings
from contextlib import contextmanager, redirect_stdout
from functools import lru_cache
from pathlib import Path
from typing import Any

from profilelens.dtypes import QueryResult, TraceInfo

logger = logging.getLogger(__name__)

COMMON_TABLES = (
    "slice",
    "track",
    "thread",
    "process",
    "thread_track",
    "process_track",
    "counter",
    "counter_track",
    "sched_slice",
    "gpu_slice",
)

DEFAULT_LOAD_TIMEOUT = 300


_TRACE_EVENTS = re.compile(rb'"traceEvents"\s*:')
_STRING = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*"', re.DOTALL)


def _outside_strings(chunk: bytes) -> tuple[bytes, bytes]:
    """Track structural brackets across chunks while ignoring quoted strings."""
    if b"\\" in chunk:
        text = _STRING.sub(b"", chunk)
        outside, quote, tail = text.partition(b'"')
    else:
        parts = chunk.split(b'"')
        outside = b"".join(parts[::2])
        quote = b'"' if len(parts) % 2 == 0 else b""
        tail = b""
    escaped = (len(tail) - len(tail.rstrip(b"\\"))) % 2
    return outside, quote + (b"\\" if quote and escaped else b"")


def check_export(path: Path) -> None:
    """Check Kineto export completeness with bounded memory before ranking."""
    opener = gzip.open if path.suffix == ".gz" else open
    found, depth, tail, last, prefix = False, 0, b"", b"", b""
    try:
        with opener(path, "rb") as stream:
            while chunk := stream.read(1 << 16):
                found = found or bool(_TRACE_EVENTS.search(tail + chunk))
                tail, last = chunk[-32:], chunk.rstrip()[-1:] or last
                text, prefix = _outside_strings(prefix + chunk)
                depth += text.count(b"{") + text.count(b"[") - text.count(b"}") - text.count(b"]")
                if depth < 0:
                    raise ValueError("closes a bracket that was not opened")
    except (OSError, EOFError, zlib.error) as error:
        detail = " (the traceEvents key is there, but the export was cut off)" if found else ""
        raise ValueError(f"cannot be read to its end{detail}: {error}") from error
    if not found:
        raise ValueError("has no traceEvents" + (" (the file is empty)" if not path.stat().st_size else ""))
    if prefix or depth:
        reason = "inside a string" if prefix else f"{depth} bracket(s) still open"
        raise ValueError(f"ends in the middle of its JSON document ({reason})")
    if last not in (b"}", b"]"):
        raise ValueError("ends with text, not a closing bracket")


class TraceProcessorUnavailable(RuntimeError):
    """No usable Perfetto trace processor binary is available."""


class TraceLoadError(ValueError):
    """A trace export failed to load."""


def trace_processor_source() -> dict:
    """Describe local trace_processor_shell availability without downloading a binary."""
    configured = os.environ.get("TRACE_PROCESSOR_BIN")
    if configured:
        return {"source": "TRACE_PROCESSOR_BIN", "path": configured, "present": os.path.isfile(configured),
                "note": "the binary named by TRACE_PROCESSOR_BIN"}
    try:
        import platform

        from perfetto.prebuilts.manifests.trace_processor_shell import TRACE_PROCESSOR_SHELL_MANIFEST
    except Exception as error:  # noqa: BLE001
        return {"source": "no_perfetto", "path": None, "present": False,
                "note": f"the perfetto package is not importable ({type(error).__name__}: {error})"}
    machine = platform.machine().lower()
    entry = next((item for item in TRACE_PROCESSOR_SHELL_MANIFEST
                  if item.get("platform") == sys.platform.lower() and machine in item.get("machine", [])), None)
    if entry is None or not entry.get("url"):
        return {"source": "no_prebuilt", "path": None, "present": False,
                "note": f"the perfetto package has no trace_processor_shell for {sys.platform}-{machine}; "
                        "set TRACE_PROCESSOR_BIN"}
    root, extension = os.path.splitext(entry["file_name"])
    cached = os.path.join(os.path.expanduser("~"), ".local", "share", "perfetto", "prebuilts",
                          f"{root}-{entry['sha256'][:16]}{extension}")
    if os.path.exists(cached):
        return {"source": "cached", "path": cached, "present": True,
                "note": "downloaded earlier by the perfetto package (SHA-256 verified then)"}
    return {"source": "download_on_first_use", "path": cached, "present": False, "url": entry["url"],
            "note": "not on this machine: the perfetto package downloads it with curl on first use (needs "
                    "network); set TRACE_PROCESSOR_BIN to a trace_processor_shell to avoid the download"}


@lru_cache(maxsize=4)
def trace_processor_version(path: str | None) -> str | None:
    """Read the installed trace processor version when available."""
    if not path or not os.path.isfile(path):
        return None
    try:
        done = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    text = (done.stdout or done.stderr or "").strip().splitlines()
    return text[0].strip() if text else None


@contextmanager
def open_profile_trace(path: Path):
    """Report processor setup errors separately from broken trace exports."""
    source = trace_processor_source()
    if not source["present"] and source["source"] != "download_on_first_use":
        detail = f"TRACE_PROCESSOR_BIN: {source['path']} (no such file)" if source["path"] else source["note"]
        raise TraceProcessorUnavailable(detail)
    try:
        lens = TraceProc(str(path), strict_gzip=True)
    except (OSError, ValueError) as error:
        raise TraceLoadError(f"{path.name}: {error}") from error
    try:
        with redirect_stdout(sys.stderr):
            _, error = lens._ensure_loaded()
        if error:
            if source["source"] == "download_on_first_use":
                raise TraceProcessorUnavailable(f"Perfetto unavailable: {error}. Set TRACE_PROCESSOR_BIN.")
            raise TraceLoadError(f"{path.name}: {error}")
        yield lens, {**source, "version": trace_processor_version(source.get("path"))}
    finally:
        lens.close()


class TraceProc:
    """Wrap Perfetto ``TraceProcessor`` for a trace file or a running server."""

    def __init__(self, trace_path: str | None = None, *, addr: str | None = None,
                 strict_gzip: bool = False) -> None:
        if not trace_path and not addr:
            raise ValueError("Either trace_path or addr must be provided")
        if trace_path and addr:
            raise ValueError("Specify trace_path or addr, not both")

        self._addr: str | None = addr
        self._tmp_decompressed: str | None = None
        if trace_path:
            path = Path(trace_path)
            if not path.exists():
                raise FileNotFoundError(f"Trace file not found: {trace_path}")
            resolved = str(path.resolve())
            if resolved.endswith(".json.gz") or (strict_gzip and resolved.endswith(".gz")):
                self._tmp_decompressed = self._decompress_gz(resolved, strict=strict_gzip)
                resolved = self._tmp_decompressed
            self._trace_path: str | None = resolved
        else:
            self._trace_path = None
        self._tp: Any | None = None

    @staticmethod
    def _decompress_gz(gz_path: str, *, strict: bool = False) -> str:
        """Allow prefix recovery for interactive queries and require complete exports for ranking."""
        import tempfile

        tmp = tempfile.NamedTemporaryFile(prefix="profilelens_", suffix=f"_{Path(gz_path).stem}", delete=False)
        logger.info("Decompressing %s -> %s", gz_path, tmp.name)
        try:
            with tmp, gzip.open(gz_path, "rb") as source:
                while True:
                    try:
                        chunk = source.read(64 * 1024 * 1024)
                    except (EOFError, OSError, zlib.error) as error:
                        if strict:
                            raise ValueError(f"Invalid compressed trace: {error}") from error
                        logger.warning("Gzip decompression incomplete (%s); recovered %.1f MB. Trace may be truncated.",
                                       str(error), tmp.tell() / 1e6)
                        break
                    if not chunk:
                        break
                    tmp.write(chunk)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
        return tmp.name

    def close(self) -> None:
        """Release the trace processor and only the temporary file this instance created."""
        backend, self._tp = self._tp, None
        try:
            if backend is not None:
                backend.close()
        finally:
            if self._tmp_decompressed:
                Path(self._tmp_decompressed).unlink(missing_ok=True)
                self._tmp_decompressed = None

    @property
    def trace_path(self) -> str:
        return self._trace_path or ""

    @property
    def server_addr(self) -> str | None:
        """HTTP address of the underlying trace_processor_shell, if loaded."""
        if self._addr:
            return self._addr
        if self._tp is None:
            return None
        try:
            conn = self._tp.http.conn
            return f"{conn.host}:{conn.port}"
        except AttributeError:
            return None

    @staticmethod
    def _bypass_proxy_for_localhost() -> dict[str, str | None]:
        """Bypass network proxies for local Perfetto connections."""
        saved: dict[str, str | None] = {}
        for key in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY",
                     "all_proxy", "ALL_PROXY"):
            saved[key] = os.environ.get(key)
            if key in os.environ:
                del os.environ[key]
        saved["no_proxy"] = os.environ.get("no_proxy")
        no_proxy = saved["no_proxy"] or ""
        if "localhost" not in no_proxy and "127.0.0.1" not in no_proxy:
            parts = [p for p in no_proxy.split(",") if p]
            parts.extend(["localhost", "127.0.0.1", "::1"])
            os.environ["no_proxy"] = ",".join(parts)
        return saved

    @staticmethod
    def _restore_proxy_env(saved: dict[str, str | None]) -> None:
        for key, val in saved.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    def _ensure_loaded(self) -> tuple[Any, str | None]:
        """Return the underlying TraceProcessor, loading on first call."""
        if self._tp is not None:
            return self._tp, None
        try:
            from perfetto.trace_processor import TraceProcessor as _TP
            from perfetto.trace_processor.api import TraceProcessorConfig

            if self._addr:
                self._tp = _TP(addr=self._addr)
                return self._tp, None

            bin_path = os.environ.get("TRACE_PROCESSOR_BIN")
            config = TraceProcessorConfig(
                bin_path=bin_path,
                load_timeout=DEFAULT_LOAD_TIMEOUT,
            )
            saved_proxy = self._bypass_proxy_for_localhost()
            try:
                self._tp = _TP(file_path=self._trace_path, config=config)
            finally:
                self._restore_proxy_env(saved_proxy)
            return self._tp, None
        except Exception as exc:
            msg = f"Failed to load trace: {exc}"
            logger.error(msg)
            return None, msg

    _QUERY_RETRIES = 5
    _QUERY_RETRY_BASE = 0.5

    def query(self, sql: str, label: str = "") -> tuple[QueryResult, str | None]:
        """Execute the trace query and retry transient connection errors."""
        tp, err = self._ensure_loaded()
        if err:
            return QueryResult(sql=sql, label=label, error=err), err

        last_exc: Exception | None = None
        retries = self._QUERY_RETRIES if self._addr else 1
        for attempt in range(retries):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = tp.query(sql)
                    df = result.as_pandas_dataframe()
                    rows = tuple(df.to_dict(orient="records"))
                cols = tuple(df.columns.tolist())
                return QueryResult(sql=sql, label=label, rows=rows, columns=cols), None
            except Exception as exc:
                last_exc = exc
                if attempt < retries - 1 and self._is_connection_error(exc):
                    delay = self._QUERY_RETRY_BASE * (2 ** attempt)
                    logger.debug("Query retry %d/%d in %.1fs: %s", attempt + 1, retries, delay, exc)
                    time.sleep(delay)
                    self._reconnect()
                    continue
                break

        msg = f"SQL error: {last_exc}"
        logger.warning(msg)
        return QueryResult(sql=sql, label=label, error=msg), msg

    @staticmethod
    def _is_connection_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(s in msg for s in ("connection refused", "connection reset", "broken pipe", "errno 111"))

    def _reconnect(self) -> None:
        if self._tp is None or self._addr is None:
            return
        try:
            import http.client
            host, _, port = self._addr.partition(":")
            self._tp.http.conn = http.client.HTTPConnection(host, int(port))
        except Exception:
            pass

    def list_tables(self) -> tuple[list[str], str | None]:
        tp, err = self._ensure_loaded()
        if err:
            return [], err
        try:
            result = tp.query(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
            df = result.as_pandas_dataframe()
            return df["name"].tolist(), None
        except Exception as exc:
            found: list[str] = []
            for t in COMMON_TABLES:
                try:
                    tp.query(f"SELECT 1 FROM {t} LIMIT 1")
                    found.append(t)
                except Exception:
                    continue
            if found:
                return found, None
            return [], f"Failed to list tables: {exc}"

    def get_schema(self, table: str) -> tuple[list[dict[str, str]], str | None]:
        """Return each column's name and type."""
        tp, err = self._ensure_loaded()
        if err:
            return [], err
        try:
            result = tp.query(f"PRAGMA table_info({table})")
            df = result.as_pandas_dataframe()
            cols = [
                {"name": row["name"], "type": row.get("type", "unknown")}
                for _, row in df.iterrows()
            ]
            return cols, None
        except Exception as exc:
            return [], f"Schema error for '{table}': {exc}"

    def trace_info(self) -> tuple[TraceInfo | None, str | None]:
        """Return the trace path, table names and slice count."""
        tables, err = self.list_tables()
        if err:
            return None, err
        row_count = 0
        tp, _ = self._ensure_loaded()
        if tp is not None:
            try:
                result = tp.query("SELECT COUNT(*) as cnt FROM slice")
                df = result.as_pandas_dataframe()
                row_count = int(df["cnt"].iloc[0])
            except Exception:
                pass
        return TraceInfo(
            path=self._trace_path,
            tables=tuple(tables),
            row_count=row_count,
        ), None
