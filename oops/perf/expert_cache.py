"""Expert residency / cache simulator for MoE decode with CPU-computed misses (CPU-only).

Question it answers: for a model whose routed experts do not all fit in VRAM (Qwen3.8-Flash-Next: 48 layers x 512
experts, top-10), what hit rate and decode tok/s does a VRAM expert cache reach on *our* machine (3090 Ti, PCIe gen3 x4
3.3 GB/s, host RAM ~49 GB/s), and how does that compare with a base that fits entirely (Qwen3.6-35B-A3B, Qwen3.8-27B)?

Design follows Strata (third_party/ext/strata, MIT; docs/HOW_IT_WORKS.md, docs/DETAILS.md "How it works"): every
expert lives in pinned host RAM, the most-used ones also in a VRAM cache; a miss is computed **in place by the CPU**
(bytes / host BW), or a fraction of misses is uploaded over PCIe and computed on the GPU; the cache adapts by swapping
hot misses in over PCIe (frequency with exponential decay, a swap budget per verify window, applied `lag` windows
later). Own implementation; no Strata code is copied.

Per verify window of T rows (draft + 1) and per layer l:
    U_l   = union of the experts the T rows route to;  hit = U_l in cache, miss = the rest
    t_l   = t_dense_l + t_fixed + max( t_hit_l ,  t_miss_l + t_sync * [miss > 0] )
    t_hit = sum_hit (bytes / (BW_gpu * eff_expert)) + extra rows * t_entry_gpu
    t_miss: CPU part (1-s) * m * bytes / (BW_host * eff_cpu) * (1 + cpu_row_slope * (rows-1)),
            PCIe part s * m * bytes / BW_pcie (then GPU compute), s chosen to balance the two (or 0)
    window = sum_l t_l + t_draft;   tok/s = tokens_per_window / window
The CPU cannot start before the layer's router, and the next layer needs the combined output, so layers are serial;
the CPU work overlaps only the GPU's hit-expert work of the same layer (Strata's "at the same time as the GPU").

Routing: `read_strata_trace` reads Strata's `--dump-routing` files (real traces); `SyntheticRouting` generates
traces with lognormal per-layer popularity, slow topic drift and token-to-token reuse, with defaults fitted to the
hit rates Strata measured on Flash-Next (see `FLASHNEXT_COVERAGE_ANCHORS`; fit in scripts/sim_expert_cache.py).

Approximation notes: rows of rejected drafts are taken from the trace like accepted ones (the window advances T rows
and credits `tokens_per_window` tokens); per-layer dense work is spread evenly over layers; no KV streaming.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HW_YAML = Path(__file__).resolve().parents[2] / "hw" / "3090ti" / "constants.yaml"

# ---------------------------------------------------------------------------------------------------------------
# Measured anchors (Strata, Qwen3.8-Flash-Next): fraction of the 24,576 (layer, expert) pairs held -> routed mass hit
# - src/program/generate.cpp (coverage-curve comment): 5,805 held -> 69.2% (IQ3_S 4-way rig, 14.9M decode lookups);
#   14,541 / 14,384 held -> 92.2% / 89.8%; 20,000 held -> 99.4% (5080 + 3090 rig).
# - bench/results/2026-10-03-community-z840-rtx3090ti: 7,911 held (IQ3_S, 3090 Ti) -> 82.4% cold first request,
#   90.6-92.3% warm (adaptive tier on, same prompt repeated), 76-85% on real agent traffic.
FLASHNEXT_COVERAGE_ANCHORS = [(5805 / 24576, 0.692), (14462 / 24576, 0.910), (20000 / 24576, 0.994)]
FLASHNEXT_WARM_ANCHOR = (7911 / 24576, 0.915)


# ---------------------------------------------------------------------------------------------------------------
@dataclass
class MoEModel:
    name: str
    n_layers: int
    n_experts: int                 # routed experts per layer (0 = dense model)
    top_k: int
    expert_bytes: float            # one expert's gate+up+down bytes
    dense_bytes: float             # non-routed bytes read once per window (attn/GDN proj, shared, router, HC, head)
    vram_fixed: float              # VRAM that is not expert cache (dense weights, KV, workspace, draft head)

    @property
    def n_pairs(self) -> int:
        return self.n_layers * self.n_experts

    @property
    def routed_bytes_per_token(self) -> float:
        return self.n_layers * self.top_k * self.expert_bytes


@dataclass
class Machine:
    name: str = "3090ti_x4_ours"
    vram_bytes: float = 23.5e9     # usable of 24 GiB (25.77e9) after CUDA context and fragmentation
    gpu_bw: float = 930e9          # sustained DRAM read (measured, PLAN §4)
    eff_dense: float = 0.85        # GEMV % SOL at B=1 (fp16/int8/int4 67-98%, measured)
    eff_expert: float = 0.72       # expert GEMVs alone, int4 71-78% (docs/user_research/measured_moe_3090ti.md)
    t_fixed: float = 12e-6         # router + top-k + combine per MoE layer (measured 11-17 us)
    t_entry_gpu: float = 0.3e-6    # each extra row of a verify window on a resident expert (estimate)
    pcie_bw: float = 3.326e9       # gen3 x4 H2D (hw/3090ti/constants.yaml)
    host_bw: float = 49e9          # host DRAM read, measured 2026-11-01 (torch fp32 sum, 16 threads, i9-12900)
    eff_cpu: float = 0.85          # CPU expert GEMV as a fraction of host BW (Strata kq_cpu_bench: 84-100% at 1 token)
    cpu_row_slope: float = 0.15    # CPU time per extra row of a group (Strata QUANTS.md: 3 tokens at 36-93% of BW)
    t_sync: float = 35e-6          # GPU->CPU->GPU round trip of one layer with misses (estimate, unmeasured here)
    t_draft: float = 0.36e-3       # draft + verify overhead per window (measured MTP verify +0.36 ms)
    pcie_split: bool = False       # also upload a share of the misses over PCIe (Strata --pcie-frac)

    @classmethod
    def ours(cls, **kw) -> "Machine":
        """Our 3090 Ti with the PCIe/DRAM constants read from hw/3090ti/constants.yaml when available."""
        m = cls(**kw)
        try:
            import yaml
            c = yaml.safe_load(HW_YAML.read_text())
            if "pcie_bw" not in kw:
                m.pcie_bw = float(c["pcie_gbps"]["h2d"]["value"]) * 1e9
        except Exception:  # noqa: BLE001 - constants are optional for the simulator
            pass
        return m


def expert_slots(model: MoEModel, machine: Machine) -> int:
    free = max(0.0, machine.vram_bytes - model.vram_fixed)
    return int(min(model.n_pairs, free // model.expert_bytes)) if model.n_experts else 0


# ---------------------------------------------------------------------------------------------------------------
# Presets. Expert sizes from Strata's pack sizes (docs/MODELS.md, docs/QUANTS.md); Flash-Next expert = 3 x 2560 x 640.
FLASHNEXT_EXPERT_BYTES = {
    "Q2_0": 34.0e9 / 24576,          # 1.38 MB, ~2.25 bpw
    "IQ2_XS": 35.5e9 / 24576,
    "IQ3_XXS": 43.0e9 / 24576,
    "IQ3_S": 15.0 * 2 ** 30 / 7911,  # 2.04 MB (z840 run: 7,911 experts in 15.0 GiB)
    "UD-Q4_K_XL": 71.7 * 2 ** 30 / 24576,
    "Q8_0": 119.5 * 2 ** 30 / 24576,
}
# Non-routed bytes per window: Strata's breakdown (QUANTS.md "Where a decode window goes"): dense Q8_0 projections
# 2.84 GB + hyper-connections 0.67 + router/shared 0.5 + head ~0.68  ->  4.69 GB.  An int4 dense path (ours) ~2.6 GB.
FLASHNEXT_DENSE = {"q8": 4.69e9, "int4": 2.6e9}


def flash_next(pack: str = "Q2_0", dense: str = "q8", vram_fixed: float | None = None) -> MoEModel:
    # z840 3090 Ti: 23.85 GB peak, 16.3 GiB of experts without vision -> ~6.3 GB fixed with Q8 dense + MTP + KV ring
    vf = vram_fixed if vram_fixed is not None else (6.3e9 if dense == "q8" else 4.2e9)
    return MoEModel(f"Qwen3.8-Flash-Next {pack} dense-{dense}", 48, 512, 10, FLASHNEXT_EXPERT_BYTES[pack],
                    FLASHNEXT_DENSE[dense], vf)


def qwen36_35b_a3b(bits: float = 4.25) -> MoEModel:
    # E=256, f=512, d=2048, top-8 (+ shared); dense per token from the llama.cpp Q4_K_M breakdown re-quantized to int4:
    # attn/GDN 1.37 GB Q8 -> 0.73, head 0.42 -> 0.27, shared 0.13, router 0.02 (fp16)  ->  ~1.15 GB
    eb = 3 * 2048 * 512 * bits / 8
    return MoEModel(f"Qwen3.6-35B-A3B int{bits:g}", 40, 256, 8, eb, 1.15e9, 3.0e9)


def qwen38_27b(bits: float = 4.25) -> MoEModel:
    return MoEModel(f"Qwen3.8-27B dense int{bits:g}", 64, 0, 0, 0.0, 27e9 * bits / 8, 27e9 * bits / 8 + 2.0e9)


# ---------------------------------------------------------------------------------------------------------------
# Routing traces
def read_strata_trace(path, n_layers: int = 48, n_experts: int = 512, top_k: int = 10) -> np.ndarray:
    """Strata `--dump-routing` file -> int16 array [n_rows, n_layers, top_k].

    Record format (tools/make_profile.py read_trace): int32 layer, int32 k, k int32 expert ids, k float32 weights.
    Records are assumed to arrive layer 0..L-1 per row; a record with k = m * top_k is split into m rows."""
    blob = Path(path).read_bytes()
    off, per_layer = 0, [[] for _ in range(n_layers)]
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        ids = np.frombuffer(blob, dtype="<i4", count=k, offset=off)
        off += 8 * k
        if 0 <= layer < n_layers and k % top_k == 0:
            for r in range(k // top_k):
                per_layer[layer].append(ids[r * top_k:(r + 1) * top_k])
    n = min(len(x) for x in per_layer)
    out = np.empty((n, n_layers, top_k), dtype=np.int16)
    for l in range(n_layers):
        out[:, l] = np.clip(np.asarray(per_layer[l][:n]), 0, n_experts - 1)
    return out


def write_strata_trace(path, routes: np.ndarray) -> None:
    """Inverse of read_strata_trace (for tests and for exporting synthetic traces)."""
    n, L, k = routes.shape
    w = np.full(k, 1.0 / k, dtype="<f4").tobytes()
    with open(path, "wb") as f:
        for t in range(n):
            for l in range(L):
                f.write(struct.pack("<ii", l, k))
                f.write(routes[t, l].astype("<i4").tobytes())
                f.write(w)


@dataclass
class SyntheticRouting:
    """Lognormal per-layer expert popularity + topic drift + token-to-token reuse, top-k by Gumbel sampling.

    sigma        spread of log-popularity across a layer's experts (static skew)
    topic_sigma  spread of a per-topic log-popularity offset, redrawn every `topic_tokens` tokens (what an adaptive
                 cache can exploit and a static profile cannot)
    reuse        log-score bonus for the previous token's experts in the same layer (verify-window union size)
    cold_frac    share of experts with an extra -cold_offset (Strata's 99.4% at 81% held needs a light tail)"""
    n_layers: int = 48
    n_experts: int = 512
    top_k: int = 10
    sigma: float = 1.2
    topic_sigma: float = 0.6
    topic_tokens: int = 1024
    reuse: float = 1.0
    cold_frac: float = 0.1         # fraction of each layer's experts that are rarely routed (light tail)
    cold_offset: float = 4.0       # their extra log-score penalty
    seed: int = 0

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.base = self.sigma * rng.standard_normal((self.n_layers, self.n_experts))
        n_cold = int(round(self.cold_frac * self.n_experts))
        if n_cold:
            for l in range(self.n_layers):
                self.base[l, rng.choice(self.n_experts, n_cold, replace=False)] -= self.cold_offset

    def generate(self, n_tokens: int, seed: int = 1) -> np.ndarray:
        rng = np.random.default_rng(seed)
        L, E, k = self.n_layers, self.n_experts, self.top_k
        out = np.empty((n_tokens, L, k), dtype=np.int16)
        topic = np.zeros((L, E))
        prev = None
        rows = np.arange(L)[:, None]
        for t in range(n_tokens):
            if t % self.topic_tokens == 0:
                topic = self.topic_sigma * rng.standard_normal((L, E))
            s = self.base + topic + rng.gumbel(size=(L, E))
            if prev is not None and self.reuse:
                s[rows, prev] += self.reuse
            idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
            out[t] = idx
            prev = idx
        return out


def pair_frequency(routes: np.ndarray, n_experts: int) -> np.ndarray:
    n, L, k = routes.shape
    flat = (np.arange(L)[None, :, None] * n_experts + routes.astype(np.int64)).ravel()
    return np.bincount(flat, minlength=L * n_experts).astype(np.float64)


def static_coverage(profile_routes: np.ndarray, eval_routes: np.ndarray, n_experts: int, fracs) -> list[float]:
    """Routed-mass hit rate of a static cache holding the profile's top fraction f of all pairs (global ranking)."""
    rank = np.argsort(-pair_frequency(profile_routes, n_experts), kind="stable")
    f_eval = pair_frequency(eval_routes, n_experts)
    tot = f_eval.sum()
    return [float(f_eval[rank[: int(round(f * rank.size))]].sum() / tot) for f in fracs]


# ---------------------------------------------------------------------------------------------------------------
@dataclass
class CachePolicy:
    """`static`: the profile's top pairs, never changed.  `adaptive`: start from the profile, then per window decay
    every pair's score by `decay`, add 1 per use, and swap up to `max_swaps` hottest misses for the coldest residents
    when hotter by `hysteresis`; swaps land `lag` windows later and use the PCIe bandwidth left in the window."""
    kind: str = "adaptive"
    decay: float = 0.97
    max_swaps: int = 32
    hysteresis: float = 0.25
    lag: int = 2


@dataclass
class SimResult:
    model: str
    machine: str
    slots: int
    frac_held: float
    hit_rate: float                # routed picks served by VRAM (Strata's "hit rate")
    union_hit_rate: float          # unique (window, layer, expert) lookups served by VRAM
    window_ms: float
    tok_s: float
    breakdown_ms: dict = field(default_factory=dict)
    swaps_per_window: float = 0.0
    pcie_util: float = 0.0

    def row(self) -> str:
        b = self.breakdown_ms
        return (f"{self.model:38s} slots {self.slots:6d} ({self.frac_held:5.1%})  hit {self.hit_rate:6.1%}  "
                f"window {self.window_ms:6.2f} ms  {self.tok_s:6.1f} tok/s  [dense {b.get('dense', 0):.2f} "
                f"hit {b.get('hit', 0):.2f} miss {b.get('miss', 0):.2f} sync {b.get('sync', 0):.2f}]  "
                f"swaps/w {self.swaps_per_window:.1f}")


def simulate(model: MoEModel, machine: Machine, routes: np.ndarray | None = None, *,
             profile_routes: np.ndarray | None = None, policy: CachePolicy | None = None,
             rows_per_window: int = 4, tokens_per_window: float = 2.8, slots: int | None = None,
             warmup_windows: int = 0) -> SimResult:
    """Simulate decode over `routes` ([n_rows, L, k]); see the module docstring for the cost model."""
    m, h = model, machine
    T = max(1, rows_per_window)
    t_dense_l = m.dense_bytes / (h.gpu_bw * h.eff_dense) / m.n_layers
    if m.n_experts == 0:                              # dense model: pure weight stream + draft overhead
        w = m.dense_bytes / (h.gpu_bw * h.eff_dense) + h.t_draft
        return SimResult(m.name, h.name, 0, 1.0, 1.0, 1.0, w * 1e3, tokens_per_window / w,
                         {"dense": m.dense_bytes / (h.gpu_bw * h.eff_dense) * 1e3})
    assert routes is not None and routes.shape[1:] == (m.n_layers, m.top_k)
    L, E, P = m.n_layers, m.n_experts, m.n_pairs
    n_slots = expert_slots(m, h) if slots is None else min(slots, P)
    prof = profile_routes if profile_routes is not None else routes
    score = pair_frequency(prof, E)
    resident = np.zeros(P, dtype=bool)
    resident[np.argsort(-score, kind="stable")[:n_slots]] = True
    score = score / max(1.0, score.max())             # the adaptive tier starts from the profile's ranking
    pol = policy or CachePolicy()
    adaptive = pol.kind == "adaptive" and 0 < n_slots < P
    pending: list[tuple[int, np.ndarray, np.ndarray]] = []

    t_cpu = m.expert_bytes / (h.host_bw * h.eff_cpu)
    t_pcie = m.expert_bytes / h.pcie_bw
    t_gpu_e = m.expert_bytes / (h.gpu_bw * h.eff_expert)
    s_split = t_cpu / (t_cpu + t_pcie) if h.pcie_split else 0.0
    layer_off = (np.arange(L) * E)[None, :, None]

    n_win = routes.shape[0] // T
    acc = dict(dense=0.0, fixed=0.0, hit=0.0, miss=0.0, sync=0.0, draft=0.0)
    picks = hits_p = uni = hits_u = 0
    swaps_done = 0
    pcie_busy = 0.0
    total = 0.0
    counted = 0
    for w in range(n_win):
        while pending and pending[0][0] <= w:      # swaps whose copies have landed
            _, ins, outs = pending.pop(0)
            resident[outs] = False
            resident[ins] = True
        flat = (routes[w * T:(w + 1) * T].astype(np.int64) + layer_off).reshape(T, -1)
        cnt = np.bincount(flat.ravel(), minlength=P)
        used = cnt > 0
        hit_mask = used & resident
        miss_mask = used & ~resident
        n_hit = hit_mask.reshape(L, E).sum(1)
        n_miss = miss_mask.reshape(L, E).sum(1)
        rows_hit = np.where(hit_mask, cnt, 0).reshape(L, E).sum(1)
        rows_miss = np.where(miss_mask, cnt, 0).reshape(L, E).sum(1)
        t_hit = n_hit * t_gpu_e + (rows_hit - n_hit) * h.t_entry_gpu
        extra = np.where(n_miss > 0, (rows_miss - n_miss) / np.maximum(n_miss, 1), 0.0)
        t_c = (1 - s_split) * n_miss * t_cpu * (1 + h.cpu_row_slope * extra)
        t_p = s_split * n_miss * (t_pcie + t_gpu_e)
        t_miss = np.maximum(t_c, t_p)
        sync = np.where(n_miss > 0, h.t_sync, 0.0)
        side = np.maximum(t_hit, t_miss + sync)
        t_win = L * (t_dense_l + h.t_fixed) + side.sum() + h.t_draft
        pcie_used = s_split * n_miss.sum() * m.expert_bytes
        if w >= warmup_windows:
            counted += 1
            total += t_win
            acc["dense"] += L * t_dense_l
            acc["fixed"] += L * h.t_fixed
            acc["draft"] += h.t_draft
            on_hit = t_hit >= t_miss + sync
            acc["hit"] += t_hit[on_hit].sum()
            acc["miss"] += t_miss[~on_hit].sum()
            acc["sync"] += sync[~on_hit].sum()
            picks += int(cnt.sum())
            hits_p += int(cnt[hit_mask].sum())
            uni += int(used.sum())
            hits_u += int(hit_mask.sum())
            pcie_busy += pcie_used
        if adaptive:
            score *= pol.decay
            score += cnt
            budget = max(0.0, h.pcie_bw * t_win - pcie_used)
            n_sw = int(min(pol.max_swaps, budget // m.expert_bytes))
            if n_sw > 0:
                cold = np.where(resident, score, np.inf)
                hot = np.where(resident, -np.inf, score)
                for _, ins, outs in pending:       # do not pick pairs already in flight
                    hot[ins] = -np.inf
                    cold[outs] = np.inf
                ins = np.argpartition(-hot, n_sw)[:n_sw]
                outs = np.argpartition(cold, n_sw)[:n_sw]
                ins = ins[np.argsort(-hot[ins])]
                outs = outs[np.argsort(cold[outs])]
                ok = hot[ins] > cold[outs] * (1 + pol.hysteresis) + 1e-9
                if ok.any():
                    pending.append((w + pol.lag, ins[ok], outs[ok]))
                    swaps_done += int(ok.sum()) if w >= warmup_windows else 0
                    if w >= warmup_windows:
                        pcie_busy += ok.sum() * m.expert_bytes
    counted = max(counted, 1)
    win = total / counted
    return SimResult(m.name, h.name, n_slots, n_slots / P, hits_p / max(picks, 1), hits_u / max(uni, 1),
                     win * 1e3, tokens_per_window / win, {k: v / counted * 1e3 for k, v in acc.items()},
                     swaps_done / counted, pcie_busy / max(total, 1e-12) / h.pcie_bw)


# Routing presets.  AGENT: fitted to Strata's static coverage anchors (rmse ~1.2 pts) and lands at ~82% adaptive hit at
# 32% held, inside the 76-85% measured on real agent traffic (z840 3090 Ti).  WARM_REPEAT: the same prompt repeated
# (z840 "warm" 90.6-92.3%): concentrated per-conversation routing; its static coverage is far below the anchors, so use
# it only as the optimistic bound.
AGENT_ROUTING = dict(sigma=1.2, topic_sigma=0.6, topic_tokens=1024, cold_frac=0.1, cold_offset=4.0)
WARM_REPEAT_ROUTING = dict(sigma=0.7, topic_sigma=1.6, topic_tokens=10 ** 9, cold_frac=0.1, cold_offset=4.0)


def touched_fraction(routes: np.ndarray, n_experts: int, chunk: int) -> float:
    """Mean fraction of all (layer, expert) pairs a prompt chunk of `chunk` rows routes to at least once."""
    n, L, _ = routes.shape
    fr = []
    for s in range(0, max(1, n - chunk + 1), max(chunk, 1)):
        fr.append(np.unique((routes[s:s + chunk].astype(np.int64) + (np.arange(L) * n_experts)[None, :, None])).size
                  / (L * n_experts))
    return float(np.mean(fr))


def prefill_tok_s(model: MoEModel, machine: Machine, prompt: int, chunk: int, routes: np.ndarray, *,
                  slots: int | None = None, gpu_flops: float = 50e12, active_params: float | None = None) -> float:
    """Prompt read speed when the experts a chunk needs and the cache lacks are streamed over PCIe (Strata's prompt
    path), overlapped with GPU compute: per chunk  max(uncached touched bytes / PCIe BW, 2 * active * C / flops)."""
    m, h = model, machine
    if m.n_experts == 0:
        act = active_params or m.dense_bytes * 8 / 4.25
        return gpu_flops / (2 * act)
    n_slots = expert_slots(m, h) if slots is None else slots
    act = active_params or (m.dense_bytes + m.routed_bytes_per_token) * 8 / 4.25
    total = 0.0
    left = prompt
    while left > 0:
        c = min(chunk, left)
        touched = touched_fraction(routes, m.n_experts, min(c, routes.shape[0]))
        # the cache holds the hottest pairs, which a chunk touches first: uncached touched ~ touched - held (>= 0)
        unc = max(0.0, touched - n_slots / m.n_pairs) * m.n_pairs * m.expert_bytes
        total += max(unc / h.pcie_bw, 2 * act * c / gpu_flops)
        left -= c
    return prompt / total
