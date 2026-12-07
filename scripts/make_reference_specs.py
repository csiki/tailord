"""Write reference ArchSpecs (from the real HF configs in models/configs/) at bf16 / int8 / int4."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.ir.hf import from_hf_config  # noqa: E402
from oops.ir.validate import validate  # noqa: E402

REFS = {  # spec name -> config file
    "Qwen3.5-4B": "Qwen_Qwen3.5-4B", "Qwen3.5-9B": "Qwen_Qwen3.5-9B", "Qwen3.5-35B-A3B": "Qwen_Qwen3.5-35B-A3B",
    "MiniCPM4.1-8B": "openbmb_MiniCPM4.1-8B", "MiniCPM4.1-8B-sparse": "openbmb_MiniCPM4.1-8B-sparse",
    "Qwen3-4B": "Qwen_Qwen3-4B", "Llama-3.2-1B": "unsloth_Llama-3.2-1B",
}
PRECISIONS = ("bf16", "int8", "int4")


def main():
    out = ROOT / "models/archspecs"
    out.mkdir(parents=True, exist_ok=True)
    for name, cfg in REFS.items():
        base = from_hf_config(ROOT / f"models/configs/{cfg}.config.json", name=name)
        base.meta["hf_config"] = f"models/configs/{cfg}.config.json"
        for p in PRECISIONS:
            s = base.with_precision(p)
            path = out / f"{name}@{p}.yaml"
            s.save(path)
            errs = [str(v) for v in validate(s) if v.severity == "error"]
            print(f"{path.name:32s} params={s.param_counts()['total'] / 1e9:6.3f}B  errors={errs}")


if __name__ == "__main__":
    main()
