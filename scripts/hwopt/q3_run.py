"""Worker for the retrofit DoE (q3_doe.py -> data/hwopt/q3/doe.json): one process per GPU, claims runs atomically
(runs/<run>/CLAIM), then train (q3_train.py) -> checkpoint evals (q3_eval.py) -> MTP head + acceptance (q3_mtp.py).
Restartable at any point (training resumes from state.pt; finished stages are skipped).

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/hwopt/q3_run.py --wave 1            # local, one GPU
    for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python scripts/hwopt/q3_run.py --wave 2 & done   # cloud node
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Q3 = ROOT / "data/hwopt/q3"
RUNS = Q3 / "runs"
# sequences per micro-batch by (parent, GPU memory class); loops / MoE (more activations) get half
MICRO = {"0.8B": {24: 4, 40: 8, 48: 8, 80: 16, 141: 16, 192: 16},
         "2B": {24: 0, 40: 2, 48: 4, 80: 8, 141: 16, 192: 16},
         "4B": {24: 0, 40: 0, 48: 0, 80: 2, 141: 8, 192: 8}}


def gpu_mem_class():
    import torch
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return max([c for c in (24, 40, 48, 80, 141, 192) if gb >= c * 0.92] or [24])


def claim(run):
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / "CLAIM", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        c = (d / "CLAIM").read_text().split()
        if len(c) >= 2 and c[0] == socket.gethostname() and not _alive(int(c[1])):
            (d / "CLAIM").unlink()                                   # stale claim from a dead local worker
            return claim(run)
        return False
    os.write(fd, f"{socket.gethostname()} {os.getpid()} {os.environ.get('CUDA_VISIBLE_DEVICES', '')}".encode())
    os.close(fd)
    return True


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def wait_disk(min_gb=40.0):
    """Block while the data disk has < min_gb free (another job filled it once: ENOSPC killed a state save)."""
    import shutil
    warned = False
    while shutil.disk_usage(RUNS).free / 2**30 < min_gb:
        if not warned:
            print(f"[{time.strftime('%T')}] disk < {min_gb:g} GB free, waiting", flush=True)
            warned = True
        time.sleep(600)


def sh(cmd, log):
    print(f"[{time.strftime('%T')}] {' '.join(cmd)[:200]}", flush=True)
    with open(log, "a") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=int, nargs="*", default=[1])
    ap.add_argument("--size", nargs="*", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="run names")
    ap.add_argument("--tokens", type=float, default=None, help="override (e.g. 50e6 for a cheaper first pass)")
    ap.add_argument("--until", type=float, default=None,
                    help="breadth-first pass: train every run only to this many tokens (resumable; LR schedule still "
                         "set by the full run length), eval its checkpoints so far, then move on")
    ap.add_argument("--no-cache", action="store_true", help="no teacher cache (online teacher)")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--e2e", action="store_true", help="pipeline test: runs renamed <run>_e2e, 2M tokens, MTP 2M tokens")
    a = ap.parse_args()
    doe = json.loads((Q3 / "doe.json").read_text())
    if a.e2e:
        doe = [dict(r, run=r["run"] + "_e2e", tokens=2e6) for r in doe]
        a.only = [x + "_e2e" for x in (a.only or [])] or None
    todo = [r for r in doe if r["wave"] in a.wave and (not a.size or r["size"] in a.size) and (not a.only or r["run"] in a.only)]
    mem = gpu_mem_class() if not a.dry else 80
    py = sys.executable
    for r in todo:
        run = r["run"]
        rd = RUNS / run
        if (rd / "PIPELINE_DONE").exists() or (a.until and (rd / f"PHASE_{a.until:g}").exists()):
            continue
        micro = MICRO[r["size"]][mem]
        if any(o["op"] in ("loop", "moe_fy") for o in r["ops"]):
            micro = max(1, micro // 2) if micro else 0
        if not micro:
            print(f"skip {run}: {r['size']} does not fit a {mem} GB GPU")
            continue
        if a.dry:
            print(f"{run}: micro {micro}, ops {r['ops']}")
            continue
        wait_disk()
        try:
            if not claim(run):
                continue
        except OSError as e:
            print(f"{run}: claim failed ({e}), retrying later", flush=True)
            (rd / "CLAIM").unlink(missing_ok=True)
            continue
        log = rd / "pipeline.log"
        tokens = a.tokens or r["tokens"]
        # checkpoints = the evaluated ones (val CE / KL is logged every 6.25M tokens anyway; disk: 1.6 GB per 0.8B ckpt)
        ck = ",".join([c for c in ("12.5e6", "50e6") if float(c) < tokens] + [f"{tokens:g}"])
        until = a.until if a.until and a.until < tokens else None
        if not a.no_cache and not (rd / "DONE").exists():
            if sh([py, str(ROOT / "scripts/hwopt/q3_teacher_cache.py"), "--parent", r["parent"], "--tokens", str(until or tokens),
                   "--data-seed", str(r.get("data_seed", 0))], log) != 0:
                print(f"{run}: teacher cache failed, training with the online teacher", flush=True)
        cmd = [py, str(ROOT / "scripts/hwopt/q3_train.py"), "--run", run, "--parent", r["parent"], "--ops", json.dumps(r["ops"]),
               "--tokens", str(tokens), "--ckpts", ck, "--micro", str(micro)]
        if r.get("data_seed"):
            cmd += ["--data-seed", str(r["data_seed"])]
        if a.no_cache:
            cmd += ["--teacher-cache", "off"]
        if until:
            cmd += ["--stop-tokens", str(until)]
        rc = 0 if (rd / "DONE").exists() else sh(cmd, log)
        while rc != 0 and micro > 1 and "OutOfMemoryError" in log.read_text()[-20000:]:
            micro //= 2                                              # resumes from state.pt (if any) at half micro
            print(f"{run}: OOM -> retry with micro {micro}", flush=True)
            with open(log, "a") as f:
                f.write(f"\n[q3_run] OOM retry micro {micro}\n")
            i = cmd.index("--micro")
            cmd[i + 1] = str(micro)
            if "--kd-chunk" not in cmd:
                cmd += ["--kd-chunk", "512"]
            rc = sh(cmd, log)
        for _ in range(6):                                           # disk full: wait for space, resume from state.pt
            if rc == 0 or "No space left on device" not in log.read_text()[-20000:]:
                break
            (rd / "state.tmp").unlink(missing_ok=True)
            print(f"{run}: disk full, waiting then resuming", flush=True)
            with open(log, "a") as f:
                f.write("\n[q3_run] ENOSPC retry\n")
            wait_disk(60.0)
            rc = sh(cmd, log)
        if rc != 0:
            print(f"{run}: training failed (see {log})", flush=True)
            (rd / "CLAIM").unlink(missing_ok=True)
            continue
        last = f"{tokens / 1e6:g}M"
        if until and not (rd / "DONE").exists():
            if not a.no_eval:
                cks = ["0"] + [f"{float(c) / 1e6:g}M" for c in ck.split(",") if float(c) <= until]
                sh([py, str(ROOT / "scripts/hwopt/q3_eval.py"), run, "--ckpts", ",".join(cks), "--delete-after"], log)
            (rd / f"PHASE_{a.until:g}").write_text(time.strftime("%F %T"))
            (rd / "CLAIM").unlink(missing_ok=True)
            continue
        if not a.no_eval:
            sh([py, str(ROOT / "scripts/hwopt/q3_eval.py"), run, "--ckpts", f"0,12.5M,50M,{last}", "--delete-after"], log)
        if not a.no_mtp and not (rd / f"ckpt_{last}" / "mtp.json").exists():
            sh([py, str(ROOT / "scripts/hwopt/q3_mtp.py"), "--ckpt", str(rd / f"ckpt_{last}"), "--tokens", "2e6" if a.e2e else "20e6"], log)
        (rd / "PIPELINE_DONE").write_text(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
