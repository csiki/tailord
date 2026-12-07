"""Export a FastMoE qckpt from a 35B QAD state.pt / final.pt (mid-run snapshot).

    CUDA_VISIBLE_DEVICES=<gpu> .venv/bin/python scripts/qad/export_35b.py data/qad/runs/d10b/state.pt OUT/qweights.pt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch

from oops.qad import student_moe as S

HF = ROOT / "models/hf/Qwen3.6-35B-A3B"
SRC = ROOT / "models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_int4/qweights_head8_mtpq.pt"
st = torch.load(sys.argv[1], weights_only=False, map_location="cpu")
model, parts, _ = S.build_student(HF, SRC)
S.load_trainable(model, parts, st["trainable"])
S.export_qckpt(model, parts, SRC, Path(sys.argv[2]), meta=dict(qad_state=sys.argv[1], qad_steps=st["step"]))
print("exported step", st["step"], "->", sys.argv[2])
