"""Time the persistent dataflow weight pass (oops/kernels/fused_pass.py) on the op-best decoder at R rows, sweep tile
configs, and log board power / SM clock / temperature / throttle reasons while it runs.
    CUDA_VISIBLE_DEVICES=1 python scripts/hwopt/fused_pass_bench.py [--rows 1,16,32,64,128] [--secs 3]
Writes data/hwopt/fused_pass.json (merged per R|config).
"""
import argparse, itertools, json, os, subprocess, sys, threading, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

Q = "power.draw,clocks.sm,clocks.mem,temperature.gpu,clocks_event_reasons.active,fan.speed"


def sampler(stop, out):
    while not stop.is_set():
        r = subprocess.run(["nvidia-smi", "--id=" + os.environ.get("NVSMI_ID", "1"), "--query-gpu=" + Q,
                            "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        try:
            p, c, cm, t, why, fan = [x.strip() for x in r.split(",")]
            out.append((float(p), float(c), float(cm), float(t), int(why, 16), fan))
        except ValueError:
            pass
        time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,16,32,64,128")
    ap.add_argument("--secs", type=float, default=3.0)
    ap.add_argument("--configs", default="128x256x4,128x512x4,64x256x4,64x512x4,128x256x8,256x256x8")
    ap.add_argument("--design", default='{"d":2944,"L":96,"k_attn":6,"nq":8,"nkv":1,"hd":128,"nv":4,"dff":4352,"vocab":65536}')
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    from oops.kernels.fused_pass import FusedPass, build_decoder
    D = json.loads(a.design)
    f = ROOT / "data/hwopt/fused_pass.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    with gpu_lock():
        gem = build_decoder(**D)
        wbytes = sum(g["w"].numel() for g in gem)
        print(f"{len(gem)} gemms, {wbytes / 1e9:.2f} GB", flush=True)
        for R, cfg in itertools.product([int(r) for r in a.rows.split(",")], a.configs.split(",")):
            BN, KP, nw = (int(v) for v in cfg.rstrip("np").split("x"))    # suffix n: no input waits (ceiling);
            try:                                                           # p: weight block preloaded to registers
                fp = FusedPass(gem, R, BN=BN, KP=KP, num_warps=nw, deps="n" not in cfg[-2:], preload="p" in cfg[-2:])
                x = torch.randn(R, D["d"], device="cuda", dtype=torch.float16)
                fp(x); torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    fp(x)
                gr.replay(); torch.cuda.synchronize()
            except Exception as e:
                print(R, cfg, "failed", repr(e)[:300], flush=True)
                continue
            smp, stop = [], threading.Event()
            th = threading.Thread(target=sampler, args=(stop, smp)); th.start()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            n = 0
            e0.record()
            t_end = time.time() + a.secs
            while time.time() < t_end:
                gr.replay(); n += 1
                if n % 10 == 0:
                    torch.cuda.synchronize()
            e1.record(); torch.cuda.synchronize()
            stop.set(); th.join()
            us = e0.elapsed_time(e1) / n * 1e3
            s = smp[3:] or smp or [(0, 0, 0, 0, 0, "")]
            why = 0
            for v in s:
                why |= v[4]
            r = dict(us=round(us, 1), gbs=round(wbytes / us / 1e3, 1), tflops=round(2 * R * wbytes / us / 1e6, 2),
                     power_w=round(sum(v[0] for v in s) / len(s), 1), sm_mhz=round(min(v[1] for v in s)),
                     mem_mhz=round(min(v[2] for v in s)), temp_c=max(v[3] for v in s), throttle=hex(why),
                     nprog=fp.nprog, **fp.res_info)
            res[f"{R}|{cfg}"] = r
            print(R, cfg, r, flush=True)
            del gr, fp
            torch.cuda.empty_cache()
            f.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
