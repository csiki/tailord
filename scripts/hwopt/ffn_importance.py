"""Per-channel FFN importance of the base model: mean |silu(gate) * up| at the down_proj input over pool sequences.
-> data/hwopt/ffn_importance.npy [n_layers, d_ff]. Quality-only, shares the GPU (no lock)."""
import os, sys, torch, numpy as np
from pathlib import Path
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
base = sys.argv[1] if len(sys.argv) > 1 else "models/hf/Qwen3.5-4B-Base"
n_seq = int(sys.argv[2]) if len(sys.argv) > 2 else 48
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda").eval()
tm = getattr(m.model, "language_model", m.model)
acc = [torch.zeros(l.mlp.down_proj.in_features, device="cuda", dtype=torch.float64) for l in tm.layers]
cnt = [0]
def hook(i):
    def f(mod, args):
        x = args[0].reshape(-1, args[0].shape[-1]).float()
        acc[i] += x.abs().sum(0).double()
    return f
hs = [l.mlp.down_proj.register_forward_pre_hook(hook(i)) for i, l in enumerate(tm.layers)]
ids = torch.load(ROOT / "data/qad/pool.pt", weights_only=False)["ids"][:n_seq]
with torch.no_grad():
    for i in range(0, n_seq, 2):
        x = ids[i:i + 2].long().cuda(); m(input_ids=x, use_cache=False); cnt[0] += x.numel()
imp = torch.stack(acc).cpu().numpy() / cnt[0]
np.save(ROOT / "data/hwopt/ffn_importance.npy", imp)
print("saved", imp.shape, "tokens", cnt[0], "per-layer top/median ratio", np.round((imp.max(1) / np.median(imp, 1))[:8], 1))
