"""Sandboxed execution of generated programs (HumanEval+ checks).

Each program runs in its own `python -I` process, in a fresh temp dir, with no network (`unshare -rn`
when unprivileged user namespaces are available), rlimits on address space / file size / CPU time, a
wall-clock timeout, and its whole process group killed afterwards. Pass == exit code 0.
"""
from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

MEM_BYTES = 4 << 30
FSIZE_BYTES = 16 << 20


@lru_cache(maxsize=1)
def _netns_prefix() -> list[str]:
    exe = shutil.which("unshare")
    if exe and subprocess.run([exe, "-rn", "true"], capture_output=True).returncode == 0:
        return [exe, "-rn"]
    return []


def _limits(cpu_s: int):
    def f():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_AS, (MEM_BYTES, MEM_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (FSIZE_BYTES, FSIZE_BYTES))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return f


def run_program(src: str, timeout_s: float = 30.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="oops_exec_") as d:
        p = os.path.join(d, "prog.py")
        with open(p, "w") as f:
            f.write(src)
        env = {"PATH": "/usr/bin:/bin", "HOME": d, "TMPDIR": d, "PYTHONHASHSEED": "0",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        cmd = _netns_prefix() + [sys.executable, "-I", "-B", p]
        proc = subprocess.Popen(cmd, cwd=d, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, preexec_fn=_limits(int(timeout_s) + 1))
        try:
            _, err = proc.communicate(timeout=timeout_s)
            ok = proc.returncode == 0
            msg = "" if ok else err.decode(errors="replace")[-400:]
        except subprocess.TimeoutExpired:
            ok, msg = False, "timeout"
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        return ok, msg


def run_many(srcs: list[str], timeout_s: float = 30.0, workers: int = 16) -> list[tuple[bool, str]]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda s: run_program(s, timeout_s), srcs))
