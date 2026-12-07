"""Locate host syncs in the fast prefill: one 35B int4 prefill under torch.cuda.set_sync_debug_mode("warn"), each
warning attributed to its innermost oops/ call site (file:line, count)."""
import collections
import os
import sys
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from oops.bench.gpu_lock import gpu_lock
    from oops.model.fast_moe import FastMoE
    D35 = ROOT / "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps"
    with gpu_lock():
        m = FastMoE.from_pretrained(str(ROOT / "models/hf/Qwen3.6-35B-A3B"), precision="int4", moe_fmt="int4",
                                    qckpt=str(D35 / "runs/gptq_int4/qweights_head8_mtpq.pt"), max_len=8192)
        m.prefill_mode = "fast"
        ids = torch.randint(0, 150000, (4096,)).tolist()
        m.prefill(ids)  # warm-up / compile
        torch.cuda.synchronize()
        sites = collections.Counter()
        orig = warnings.showwarning

        def hook(message, category, filename, lineno, file=None, line=None):
            st = [f for f in traceback.extract_stack() if "/oops/" in f.filename and "find_syncs" not in f.filename]
            fr = st[-1] if st else None
            sites[f"{fr.filename.split('/oops/', 1)[1]}:{fr.lineno} {fr.line}" if fr else f"{filename}:{lineno}"] += 1
        warnings.showwarning = hook
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        m.prefill(ids)
        torch.cuda.set_sync_debug_mode(0)
        warnings.showwarning = orig
        print("total syncs", sum(sites.values()))
        for s, n in sites.most_common(40):
            print(f"{n:5d}  {s}")


if __name__ == "__main__":
    main()
