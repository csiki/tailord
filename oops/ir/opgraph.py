"""Lower an ArchSpec to an OpGraph for one step type.

Step types
  decode(B, L)        B sequences, 1 new token each, context L
  prefill(T, L0=0)    one sequence, chunk of T tokens after L0 cached tokens (logits for the last token only)
  verify(k, L, B=1)   MTP/drafter verification: k+1 tokens per sequence through the main model
  draft(L, B=1)       one MTP draft token: MTP glue + mtp_depth MTP blocks + lm_head

A NoOp mixer / channel (catalog family "identity") emits no nodes: the branch and its pre-norm are absent.

Each Node carries FLOPs and bytes by memory level:
  w_bytes            weights streamed from DRAM
  c_read / c_write   KV cache / recurrent state (DRAM)
  a_read / a_write   activations (L2-resident when small; the SOL model decides)
Node.par is the number of CTAs the node can keep busy (one per >= 32 KiB of DRAM traffic, the granularity at
which a streaming kernel still gets full per-CTA bandwidth), used with the measured BW-vs-CTAs curve.

Per-op mixer FLOPs/cache bytes come from the catalog formulas (so lowering and catalog stay consistent);
the lowering only decides how they split into nodes (projections vs core).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .archspec import ArchSpec, LayerSlot, OpSpec, is_noop
from .catalog import load_catalog

CTA_BYTES = 32 * 1024
GQA_LIKE = {"MHA", "MQA", "GQA", "GatedGQA", "SlidingWindowAttention", "SWA_LearnableSink", "InfLLMv2"}
MLA_LIKE = {"MLA", "GatedMLA_NoPE", "DSA"}
RECURRENT = {"GatedDeltaNet", "KDA", "Mamba2"}


@dataclass(frozen=True)
class Step:
    kind: str = "decode"   # decode | prefill | verify | draft
    batch: int = 1
    ctx: int = 4096        # context already in cache (decode: position of the new token)
    tokens: int = 1        # new tokens per sequence (prefill chunk T, verify k+1)

    @property
    def M(self) -> int:
        return self.batch * self.tokens

    @classmethod
    def decode(cls, batch=1, ctx=4096):
        return cls("decode", batch, ctx, 1)

    @classmethod
    def prefill(cls, T=4096, ctx=0):
        return cls("prefill", 1, ctx, T)

    @classmethod
    def verify(cls, k=1, ctx=4096, batch=1):
        return cls("verify", batch, ctx, k + 1)

    @classmethod
    def draft(cls, ctx=4096, batch=1):
        return cls("draft", batch, ctx, 1)


@dataclass
class Node:
    name: str
    layer: int
    op: str
    kind: str              # gemm | attn | recurrent | conv | norm | embed | router | elementwise
    mma: str               # compute pipe: bf16_acc32 | fp16_acc32 | fp16_acc16 | int8_acc32 | fp32_ffma
    flops: float = 0.0
    w_bytes: float = 0.0
    c_read: float = 0.0
    c_write: float = 0.0
    a_read: float = 0.0
    a_write: float = 0.0
    shape: dict = field(default_factory=dict)
    w_bits: float = 16
    tensor_class: str = ""

    @property
    def dram_read(self) -> float:
        return self.w_bytes + self.c_read

    @property
    def dram_write(self) -> float:
        return self.c_write

    @property
    def par(self) -> int:
        return max(1, math.ceil((self.dram_read + self.dram_write) / CTA_BYTES))


@dataclass
class OpGraph:
    spec: ArchSpec
    step: Step
    nodes: list[Node] = field(default_factory=list)
    edges: list[tuple[int, int]] = field(default_factory=list)

    def add(self, node: Node, deps: tuple[int, ...] | None = None) -> int:
        i = len(self.nodes)
        self.nodes.append(node)
        for d in (deps if deps is not None else ((i - 1,) if i else ())):
            self.edges.append((d, i))
        return i

    def total(self, attr: str) -> float:
        return sum(getattr(n, attr) for n in self.nodes)


class _Lowerer:
    def __init__(self, spec: ArchSpec, step: Step):
        self.s, self.st, self.cat = spec, step, load_catalog()
        self.g = OpGraph(spec, step)
        self.ab = spec.precision.act / 8
        self.env_extra = {"b": spec.precision.kv_cache / 8, "b_s": spec.precision.state / 8}

    # ---------------------------------------------------------------- primitives
    def mma_for(self, cls: str) -> str:
        bits = self.s.precision.bits(cls)
        if bits >= 16:
            return "bf16_acc32"
        if bits == 8 and self.s.precision.w8a8:
            return "int8_acc32"
        return "fp16_acc32"  # weight-only quant: dequantize to fp16 mma

    def lin(self, name, layer, op, N, K, cls, M=None, w_elems=None, flops=None):
        M = self.st.M if M is None else M
        w_elems = N * K if w_elems is None else w_elems
        return self.g.add(Node(
            name=name, layer=layer, op=op, kind="gemm", mma=self.mma_for(cls),
            flops=2 * M * N * K if flops is None else flops,
            w_bytes=self.s.precision.weight_bytes(cls, w_elems), a_read=M * K * self.ab, a_write=M * N * self.ab,
            shape={"M": M, "N": N, "K": K}, w_bits=self.s.precision.bits(cls), tensor_class=cls))

    def norm(self, name, layer, M=None):
        M = self.st.M if M is None else M
        d = self.s.d_model
        self.g.add(Node(name, layer, "RMSNorm", "norm", "fp32_ffma", flops=4 * M * d, w_bytes=d * 2,
                        a_read=M * d * self.ab, a_write=M * d * self.ab, shape={"M": M, "N": d},
                        tensor_class="norm"))

    def env(self, op: OpSpec, **kw) -> dict:
        return {**self.s.env(op), **self.env_extra, **kw}

    # ---------------------------------------------------------------- context helpers
    def ctx_terms(self, opc, op: OpSpec):
        """(core flops per seq, cache read per seq, cache write per seq) for this step."""
        st, cat = self.st, self.cat[op.op]
        q, L = st.tokens, st.ctx
        if st.kind == "prefill":
            tm = L + (q + 1) / 2  # mean causal context of the chunk
            per_tok = cat.eval("flops_decode", **self.env(op, t=tm)) - 2 * opc
            rd = cat.eval("cache_bytes", **self.env(op, t=L)) if L else 0.0
            if cat.name in RECURRENT:  # chunked scan: state read once, written once
                per_tok = cat.eval("flops_prefill", **self.env(op, T=q)) - 2 * opc
                wr = cat.eval("cache_write", **self.env(op, t=L + q))
            else:
                wr = cat.eval("cache_bytes", **self.env(op, t=L + q)) - rd
            return per_tok * q, rd, wr
        # decode / verify / draft: q queries share one pass over the cache
        per_tok = cat.eval("flops_decode", **self.env(op, t=L + q)) - 2 * opc
        rd = cat.eval("cache_read", **self.env(op, t=L + q))
        if cat.name in RECURRENT:  # state read + written once per step (q > 1 tokens are scanned in-register)
            wr = cat.eval("cache_write", **self.env(op, t=L + q))
        else:
            wr = cat.eval("cache_write", **self.env(op, t=L + q)) * q
        return per_tok * q, rd, wr

    # ---------------------------------------------------------------- mixers
    def mixer(self, i: int, op: OpSpec):
        name, d, hp, B = op.op, self.s.d_model, op.hp, self.st.batch
        cat = self.cat[name]
        if name in GQA_LIKE:
            n_h, n_kv, d_h, gate = hp["n_h"], hp.get("n_kv", hp["n_h"]), hp["d_h"], hp.get("gate", 0)
            if name == "MQA":
                n_kv = 1
            nq = n_h * d_h * (1 + gate)
            self.lin(f"L{i}.qkv", i, name, nq + 2 * n_kv * d_h, d, "attn")
            proj = (nq + 2 * n_kv * d_h) * d + n_h * d_h * d
            fl, rd, wr = self.ctx_terms(proj, op)
            M = self.st.M
            self.g.add(Node(f"L{i}.attn", i, name, "attn", "fp16_acc32", flops=fl * B, c_read=rd * B,
                            c_write=wr * B, a_read=M * (nq + 2 * n_kv * d_h) * self.ab, a_write=M * n_h * d_h * self.ab,
                            shape={"B": B, "q": self.st.tokens, "L": self.st.ctx, "n_h": n_h, "n_kv": n_kv,
                                   "d_h": d_h}, tensor_class="kv"))
            self.lin(f"L{i}.o_proj", i, name, d, n_h * d_h, "attn")
        elif name in MLA_LIKE:
            e = cat.env(**self.env(op))
            q_w, kv_a, kv_b, o_w = e["q"], d * (e["d_c"] + e["d_r"]), e["d_c"] * e["n_h"] * (e["d_n"] + e["d_v"]), \
                e["o"] + e["g"]
            idx = e.get("idx", 0)
            self.lin(f"L{i}.q_proj", i, name, e["n_h"] * (e["d_n"] + e["d_r"]), d, "attn", w_elems=q_w,
                     flops=2 * self.st.M * q_w)
            self.lin(f"L{i}.kv_a", i, name, e["d_c"] + e["d_r"], d, "attn", w_elems=kv_a + idx,
                     flops=2 * self.st.M * (kv_a + idx))
            # absorbed decode: kv_b is read as weights and applied on the q / output side
            absorbed = 2 * e["n_h"] * e["d_n"] * e["d_c"] + 2 * e["n_h"] * e["d_c"] * e["d_v"]
            proj_and_absorb = q_w + kv_a + idx + o_w + absorbed / 2
            fl, rd, wr = self.ctx_terms(proj_and_absorb, op)
            M = self.st.M
            self.g.add(Node(f"L{i}.attn", i, name, "attn", "fp16_acc32", flops=fl * B + M * absorbed,
                            w_bytes=self.s.precision.weight_bytes("attn", kv_b), c_read=rd * B, c_write=wr * B,
                            a_read=M * e["n_h"] * (e["d_n"] + e["d_r"]) * self.ab,
                            a_write=M * e["n_h"] * e["d_v"] * self.ab,
                            shape={"B": B, "q": self.st.tokens, "L": self.st.ctx, "n_h": e["n_h"], "d_c": e["d_c"]},
                            tensor_class="kv"))
            self.lin(f"L{i}.o_proj", i, name, d, e["n_h"] * e["d_v"], "attn", w_elems=o_w,
                     flops=2 * self.st.M * o_w)
        elif name in RECURRENT:
            e = cat.env(**self.env(op))
            total = cat.eval("params", **self.env(op))
            out_k = e.get("n_v", e.get("n_h", 1)) * e.get("d_v", 0) if name != "Mamba2" else e["e"] * d
            conv_w = e["K"] * e["cd"]
            in_w = total - out_k * d - conv_w
            self.lin(f"L{i}.in_proj", i, name, round(in_w / d), d, "mixer", w_elems=in_w,
                     flops=2 * self.st.M * in_w)
            fl, rd, wr = self.ctx_terms(in_w + out_k * d, op)
            M = self.st.M
            self.g.add(Node(f"L{i}.scan", i, name, "recurrent",
                            "fp32_ffma" if self.st.kind != "prefill" else "bf16_acc32",
                            flops=fl * B, w_bytes=conv_w * 2, c_read=rd * B, c_write=wr * B,
                            a_read=M * e["cd"] * self.ab, a_write=M * out_k * self.ab,
                            shape={"B": B, "q": self.st.tokens, "state_bytes": rd}, tensor_class="state"))
            self.lin(f"L{i}.out_proj", i, name, d, out_k, "mixer")
        else:  # generic catalog op: one node from its formulas
            p = cat.eval("params", **self.env(op))
            fl, rd, wr = self.ctx_terms(0, op) if cat.has("cache_bytes") else (
                cat.eval("flops_decode", **self.env(op, t=self.st.ctx)) * self.st.tokens, 0.0, 0.0)
            self.g.add(Node(f"L{i}.{name}", i, name, "gemm", self.mma_for("attn"), flops=fl * B,
                            w_bytes=self.s.precision.weight_bytes("attn", p), c_read=rd * B, c_write=wr * B,
                            a_read=self.st.M * d * self.ab, a_write=self.st.M * d * self.ab, tensor_class="attn"))

    # ---------------------------------------------------------------- channel mixers
    def channel(self, i: int, op: OpSpec):
        name, d, hp, M = op.op, self.s.d_model, op.hp, self.st.M
        if name == "SwiGLU":
            self.lin(f"L{i}.gate_up", i, name, 2 * hp["f"], d, "ffn")
            self.lin(f"L{i}.down", i, name, d, hp["f"], "ffn")
        elif name == "MLP_GELU":
            self.lin(f"L{i}.up", i, name, hp["f"], d, "ffn")
            self.lin(f"L{i}.down", i, name, d, hp["f"], "ffn")
        elif name == "MoE":
            E, k, fe = hp["E"], hp["k"], hp["f_e"]
            self.lin(f"L{i}.router", i, name, E, d, "router")
            uniq = E * (1 - (1 - k / E) ** M)  # expected distinct experts touched by M tokens
            self.lin(f"L{i}.experts.gate_up", i, name, 2 * fe, d, "experts", w_elems=uniq * 2 * fe * d,
                     flops=2 * M * k * 2 * fe * d)
            self.lin(f"L{i}.experts.down", i, name, d, fe, "experts", w_elems=uniq * fe * d,
                     flops=2 * M * k * fe * d)
            if hp.get("s", 0):
                fs = hp["f_s"] * hp["s"]
                self.lin(f"L{i}.shared.gate_up", i, name, 2 * fs, d, "ffn")
                self.lin(f"L{i}.shared.down", i, name, d, fs, "ffn")
                if hp.get("shared_gate"):
                    self.lin(f"L{i}.shared.gate", i, name, 1, d, "router")
        else:
            cat = self.cat[name]
            p = cat.eval("params", **self.env(op))
            fl = cat.eval("flops_decode", **self.env(op))
            self.g.add(Node(f"L{i}.{name}", i, name, "gemm", self.mma_for("ffn"), flops=fl * M,
                            w_bytes=self.s.precision.weight_bytes("ffn", p), a_read=M * d * self.ab,
                            a_write=M * d * self.ab, tensor_class="ffn"))

    # ---------------------------------------------------------------- whole step
    def layer(self, i: int, ly: LayerSlot):
        if not is_noop(ly.mixer):
            self.norm(f"L{i}.norm1", i)
            self.mixer(i, ly.mixer)
        if not is_noop(ly.channel):
            self.norm(f"L{i}.norm2", i)
            self.channel(i, ly.channel)

    def head(self, M_logits: int):
        s = self.s
        self.norm("final_norm", s.n_layers, M=M_logits)
        self.lin("lm_head", s.n_layers, "LMHead", s.vocab, s.d_model, "lm_head", M=M_logits)

    def embed(self):
        s, M = self.s, self.st.M
        cls = "lm_head" if s.tied else "embed"
        self.g.add(Node("embed", -1, "InputEmbedding", "embed", "fp32_ffma",
                        w_bytes=s.precision.weight_bytes(cls, M * s.d_model), a_write=M * s.d_model * self.ab,
                        shape={"M": M, "N": s.d_model}, tensor_class=cls))

    def run(self) -> OpGraph:
        s, st = self.s, self.st
        self.embed()
        if st.kind == "draft":
            if not (s.mtp_heads and s.mtp_layer):
                raise ValueError(f"{s.name} has no MTP head")
            i = s.n_layers
            self.norm("mtp.pre_norms", i)
            self.lin("mtp.fc", i, "MTP", s.d_model, 2 * s.d_model, "mtp_fc")
            for j in range(s.mtp_depth):
                self.layer(i + j, s.mtp_layer)
            self.head(st.M)
            return self.g
        for i, ly in enumerate(s.layers):
            self.layer(i, ly)
        self.head(st.batch if st.kind == "prefill" else st.M)
        return self.g


def lower(spec: ArchSpec, step: Step) -> OpGraph:
    return _Lowerer(spec, step).run()


# -------------------------------------------------------------------------------- memory footprint
def weight_bytes_by_class(spec: ArchSpec) -> dict:
    """Resident weight bytes per tensor class (all experts, MTP included)."""
    cat, P, d = load_catalog(), spec.precision, spec.d_model
    n: dict[str, float] = {}

    def acc(cls, x):
        n[cls] = n.get(cls, 0) + x

    acc("lm_head" if spec.tied else "embed", spec.vocab * d)
    if not spec.tied:
        acc("lm_head", spec.vocab * d)
    acc("norm", d)
    slots = list(spec.layers) + ([spec.mtp_layer] * (spec.mtp_heads * spec.mtp_depth) if spec.mtp_layer else [])
    for ly in slots:
        acc("norm", spec.slot_params(ly)["norm"])
        m = cat[ly.mixer.op]
        if not is_noop(ly.mixer):
            acc("mixer" if m.is_recurrent else "attn", m.eval("params", **spec.env(ly.mixer)))
        c, hp = ly.channel, ly.channel.hp
        if is_noop(c):
            pass
        elif c.op == "MoE":
            acc("experts", hp["E"] * 3 * d * hp["f_e"])
            acc("ffn", hp.get("s", 0) * 3 * d * hp.get("f_s", 0))
            acc("router", d * hp["E"] + hp.get("shared_gate", 0) * d)
        else:
            acc("ffn", cat[c.op].eval("params", **spec.env(c)))
    if spec.mtp_heads:
        acc("mtp_fc", spec.mtp_heads * 2 * d * d)
        acc("norm", spec.mtp_heads * 3 * d)
    return {k: P.weight_bytes(k, v) for k, v in n.items()}


def cache_bytes(spec: ArchSpec, ctx: int, batch: int = 1, include_mtp: bool = True) -> float:
    cat = load_catalog()
    extra = {"b": spec.precision.kv_cache / 8, "b_s": spec.precision.state / 8}
    slots = list(spec.layers) + ([spec.mtp_layer] * (spec.mtp_heads * spec.mtp_depth)
                                 if include_mtp and spec.mtp_layer else [])
    tot = 0.0
    for ly in slots:
        op = cat[ly.mixer.op]
        if op.has("cache_bytes") and not is_noop(ly.mixer):
            tot += op.eval("cache_bytes", **{**spec.env(ly.mixer), **extra, "t": ctx})
    return tot * batch


def vram_breakdown(spec: ArchSpec, ctx: int | None = None, batch: int = 1, reserve_gb: float = 1.0,
                   prefill_chunk: int = 2048) -> dict:
    """Bytes: weights + KV/state at ctx + activation workspace (one prefill chunk) + reserve (CUDA ctx, allocator)."""
    ctx = ctx or spec.max_context
    w = sum(weight_bytes_by_class(spec).values())
    c = cache_bytes(spec, ctx, batch)
    widest = max([spec.d_model] + [2 * ly.channel.hp.get("f", 0) for ly in spec.layers] +
                 [2 * ly.channel.hp.get("f_e", 0) * ly.channel.hp.get("k", 0) for ly in spec.layers])
    act = prefill_chunk * (4 * spec.d_model + widest) * 2 + spec.vocab * 4 * batch
    r = reserve_gb * 2 ** 30
    return {"weights": w, "cache": c, "activations": act, "reserve": r, "total": w + c + act + r}
