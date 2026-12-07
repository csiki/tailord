"""PLAN v2 §2.2 hard rules. validate(spec) -> list[Violation] (empty = valid).

Severity: "error" blocks the spec; "warn" is reported but allowed. Track A specs are derived from an already
trained parent, so the *trainability* rules (hybrid ratio, gate/QK-norm) are warnings for them when the
parent itself has the property; precision, state dtype, tier and VRAM rules are errors on both tracks.
"""
from __future__ import annotations

from dataclasses import dataclass

from .archspec import ArchSpec, is_noop
from .catalog import load_catalog
from .opgraph import vram_breakdown

MAX_LINEAR_PER_GLOBAL = 3      # MiniMax 7:1 multi-hop deficit; Kimi 7:1 and 15:1 worse
FLOOR_BITS = {"router": 16,    # rulebook moe_router_experts: router_dtype in [bf16, fp32]
              "embed": 8, "norm": 8, "lm_head": 16}
VRAM_BYTES = 24 * 2 ** 30


@dataclass
class Violation:
    rule: str
    severity: str
    msg: str
    layer: int | None = None

    def __str__(self):
        where = f" (layer {self.layer})" if self.layer is not None else ""
        return f"[{self.severity}] {self.rule}{where}: {self.msg}"


def _kind(op_name: str) -> str:
    """global | local | linear | none (NoOp: branch removed) | other, for a mixer op."""
    if is_noop(op_name):
        return "none"
    op = load_catalog()[op_name]
    if op.is_recurrent:
        return "linear"
    if op.is_softmax:
        if "local" in op.family or op_name in ("SlidingWindowAttention", "SWA_LearnableSink", "HeadGatedSWA_S3F1",
                                               "ChunkedLocalAttention"):
            return "local"
        return "global"
    return "other"


def validate(spec: ArchSpec, vram_bytes: float = VRAM_BYTES, reserve_gb: float = 1.0) -> list[Violation]:
    cat = load_catalog()
    out: list[Violation] = []
    trn = "warn" if spec.track == "A" else "error"   # severity of trainability rules
    P = spec.precision

    def add(rule, sev, msg, layer=None):
        out.append(Violation(rule, sev, msg, layer))

    # ---------------------------------------------------------------- ops exist + tier by track
    slots = [(i, ly) for i, ly in enumerate(spec.layers)] + ([(None, spec.mtp_layer)] if spec.mtp_layer else [])
    for i, ly in slots:
        for o in (ly.mixer, ly.channel):
            if o.op not in cat:
                add("unknown_op", "error", f"{o.op!r} not in catalog", i)
                continue
            op = cat[o.op]
            if not op.has("params"):
                add("no_formula", "error", f"{op.name} has no machine-evaluable params formula "
                                           f"(status {op.formula_status}); cannot size or lower it", i)
            if op.tier == "X":
                add("tier", "error", f"{op.name} is excluded: {op.tier_reason}", i)
            elif op.tier == "E":
                if spec.track == "B" and spec.experimental:
                    add("tier", "warn", f"{op.name} is tier E (experimental, track-B proxy only)", i)
                else:
                    add("tier", "error", f"{op.name} is tier E: only allowed in track B with experimental=true", i)
    if any(v.rule == "unknown_op" for v in out):
        return out

    # ---------------------------------------------------------------- global attention / hybrid ratio
    kinds = [_kind(ly.mixer.op) for ly in spec.layers]
    n_glob, n_lin = kinds.count("global"), kinds.count("linear")
    n_local_nosink = sum(1 for ly, k in zip(spec.layers, kinds) if k == "local" and not ly.mixer.hp.get("sink")
                         and ly.mixer.op != "SWA_LearnableSink")
    if n_glob == 0:
        add("global_attention", "error", "no global softmax-attention layer (pure linear / local is excluded)")
    else:
        if n_lin / n_glob > MAX_LINEAR_PER_GLOBAL:
            add("hybrid_ratio", trn, f"linear:global = {n_lin}:{n_glob} > {MAX_LINEAR_PER_GLOBAL}:1")
        if n_local_nosink / n_glob > MAX_LINEAR_PER_GLOBAL:
            add("swa_ratio", trn, f"SWA-without-sink:global = {n_local_nosink}:{n_glob} > {MAX_LINEAR_PER_GLOBAL}:1")
    # a NoOp mixer contributes nothing: the rule applies to the last layer that has a mixer
    real = [i for i, k in enumerate(kinds) if k != "none"]
    if real and kinds[real[-1]] != "global":
        add("last_layer_global", trn, f"last mixer is {spec.layers[real[-1]].mixer.op} ({kinds[real[-1]]})",
            real[-1])

    # ---------------------------------------------------------------- gate + QK-norm / QK-clip on softmax attention
    for i, ly in slots:
        if _kind(ly.mixer.op) not in ("global", "local"):
            continue
        hp, fam = ly.mixer.hp, cat[ly.mixer.op].family
        latent = "latent" in fam or ly.mixer.op in ("MLA", "DSA", "GatedMLA_NoPE")
        if latent and not hp.get("qk_clip"):
            add("qk_clip", trn, f"{ly.mixer.op}: latent attention needs QK-clip (QK-norm incompatible)", i)
        if not latent and not (hp.get("qk_norm") or hp.get("qk_clip")):
            add("qk_norm", trn, f"{ly.mixer.op}: softmax attention without QK-norm/QK-clip", i)
        if not (hp.get("gate") or ly.mixer.op in ("GatedGQA", "GatedMLA_NoPE")):
            add("output_gate", trn, f"{ly.mixer.op}: softmax attention without sigmoid output gate", i)

    # ---------------------------------------------------------------- recurrent state precision
    for i, ly in slots:
        if cat[ly.mixer.op].is_recurrent and P.state < 32 and not ly.mixer.hp.get("bounded_decay"):
            add("state_fp32", "error", f"{ly.mixer.op}: recurrent state at {P.state} bit without bounded decay", i)
            break

    # ---------------------------------------------------------------- precision floors
    for cls, floor in FLOOR_BITS.items():
        if P.bits(cls) < floor:
            add("precision_floor", "error", f"{cls} at {P.bits(cls)} bit < {floor}")
    if spec.tied and P.bits("embed") != P.bits("lm_head"):
        add("precision_tied", "error", f"tied embedding: embed {P.bits('embed')} bit != lm_head "
                                       f"{P.bits('lm_head')} bit (one tensor)")
    for cls in ("attn", "mixer", "ffn", "experts", "mtp_fc"):
        b = P.bits(cls)
        if b == 3 and not spec.meta.get("qat_ladder_3bit_ok"):
            add("lowbit", "error", f"{cls} at 3 bit requires a passing QAT ladder (meta.qat_ladder_3bit_ok)")
        elif b < 3:
            sev = "warn" if (spec.track == "B" and spec.experimental) else "error"
            add("lowbit", sev, f"{cls} at {b} bit: 2-bit/ternary are track-B experiments only")
    if P.kv_cache < 4:
        add("kv_bits", "error", f"KV cache at {P.kv_cache} bit < 4")

    # ---------------------------------------------------------------- VRAM at max context
    if any(v.rule == "no_formula" for v in out):
        return out
    vr = vram_breakdown(spec, spec.max_context, 1, reserve_gb)
    if vr["total"] > vram_bytes:
        add("vram", "error", f"needs {vr['total'] / 2**30:.1f} GiB at ctx {spec.max_context} "
                             f"(weights {vr['weights'] / 2**30:.1f}, cache {vr['cache'] / 2**30:.1f}) "
                             f"> {vram_bytes / 2**30:.0f} GiB")
    return out


def errors(spec: ArchSpec, **kw) -> list[Violation]:
    return [v for v in validate(spec, **kw) if v.severity == "error"]
