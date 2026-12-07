"""bf16 parent reference for MoE models that do not fit the 24 GB card (Qwen3.6-35B-A3B: 67 GB bf16).

Placement: everything except the routed/shared expert weights is resident on the GPU in bf16 (embedding, lm_head,
attention / GDN projections, norms, router: ~5 GB); the stacked expert tensors (gate/up [E+1, f, d], down
[E+1, d, f], 1.6 GB per layer, 64 GB total) stay in host RAM. The registry op "moe" gets impl "offload":
  * calls with >= `stream_min` tokens (prefill, scoring): the layer's experts are copied to a GPU buffer
    (~0.5 s per layer at the gen3 x4 link) and the reference op runs on the GPU;
  * smaller calls (decode steps): routing on the GPU (exactly the reference rule), expert FFNs on the CPU in bf16
    for the touched experts only, result added back on the GPU in the reference order.
Numerics = oops.model.ref_ops.moe (verified bit-exact against transformers' Qwen3_5MoeSparseMoeBlock in bf16,
tests/test_moe_ref.py); the CPU expert matmuls round like any bf16 GEMM with fp32 accumulation.

`ParentMoEModel` is an eval `Model` (oops.eval.model protocol): scoring = the reference forward (OOpSModel._score),
generation = batched lock-step greedy decoding with shared-prefix reuse (few-shot prompts), resumable through a
per-request sqlite cache (a killed chunk loses at most one group).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from oops.eval.v3t.tasks import THINK_END_TOKENS as _THINK_END
from oops.eval.v3t.tasks import visible as _visible

from . import registry as R
from .ref_ops import moe as moe_ref

BACKEND_VERSION = "oops-parent-offload-1"
_BUF: dict = {}
STREAM_MIN = [4096]


@R.register("moe", impl="offload")
def moe_offload(x, router, gate, up, down, k: int, shared: bool = True):
    if gate.device.type == "cuda":
        return moe_ref(x, router, gate, up, down, k, shared)
    B, T, d = x.shape
    if B * T >= STREAM_MIN[0]:
        bufs = []
        for i, w in enumerate((gate, up, down)):
            b = _BUF.get((i, tuple(w.shape)))
            if b is None:
                b = _BUF[(i, tuple(w.shape))] = torch.empty(w.shape, dtype=w.dtype, device=x.device)
            bufs.append(b)
        ll = _LL.get(gate.data_ptr())
        if ll is not None:   # opt-in (OOPS_PARENT_LOSSLESS): compressed unit -> GPU decode, same bf16 bytes
            ll[0].load(ll[1], bufs)
        else:
            for b, w in zip(bufs, (gate, up, down)):
                b.copy_(w)
        return moe_ref(x, router, *bufs, k, shared)
    h = x.reshape(-1, d)
    E = router.shape[0] - 1
    logits = F.linear(h, router[:E])
    probs = torch.softmax(logits, dim=-1, dtype=torch.float)
    top, idx = torch.topk(probs, k, dim=-1)
    top = (top / top.sum(-1, keepdim=True)).to(logits.dtype)
    hc, idc, tc = h.cpu(), idx.cpu(), top.cpu()          # sync point; GPU then runs the shared expert meanwhile
    sh = None
    if shared:
        sg_, su_, sd_ = _SHARED[gate.data_ptr()]
        sh = torch.sigmoid(F.linear(h, router[E:E + 1])) * F.linear(F.silu(F.linear(h, sg_)) * F.linear(h, su_), sd_)
    from .cpu_experts import routed_experts
    out = routed_experts(hc, idc, tc, gate, up, down).to(x.device, non_blocking=True)
    if shared:
        out = out + sh
    return out.view(B, T, d)


_SHARED: dict = {}
_LL: dict = {}   # gate.data_ptr() -> (oops.lossless.stream.ExpertLossless, layer index); empty unless opted in


EXPERT_CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "parent_experts"


def _drop_page_cache(files):
    """Ask the kernel to drop the (clean) cached pages of these files: POSIX_FADV_DONTNEED, no data change."""
    import os
    for fn in files:
        fd = os.open(fn, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _expert_files(path: Path, i: int):
    d = EXPERT_CACHE / path.name
    return [d / f"L{i:02d}_{n}.bin" for n in ("gate", "up", "down")]


def _map_experts(f, files):
    """Point the expert stacks at read-only file mappings (page cache: shared by every process that maps them and
    reclaimable under memory pressure, unlike private RAM)."""
    for t, fn in zip((f.gate, f.up, f.down), files):
        t.data = torch.from_file(str(fn), shared=False, size=t.numel(), dtype=t.dtype).view(t.shape)


def _cached_moe_load(f):
    """MoE.load for a cache hit: router (+ shared gate) from the checkpoint, expert stacks from the cache files."""
    from .layers import _set

    def load(get, sel, parent_hp, keep_dtype=False):
        r = get("gate.weight")
        sg = get("shared_expert_gate.weight") if f.shared else torch.zeros_like(r[:1])
        _set(f.router, torch.cat([r, sg], 0), keep_dtype)
    return load


def load_offloaded(path, device="cuda", load_mtp: bool = False):
    """OopsModel in bf16 with the expert stacks in host RAM (see module doc)."""
    from oops.ir.hf import from_hf_config
    from .model import HFCheckpoint, ModelConfig, OopsModel
    path = Path(path)
    hf_cfg = json.loads((path / "config.json").read_text())
    cfg = ModelConfig.from_hf(hf_cfg, None, dtype=torch.bfloat16)
    spec = from_hf_config(hf_cfg, name=path.name)
    if not load_mtp:
        spec.mtp_heads, spec.mtp_layer = 0, None
    m = OopsModel(spec, cfg, device="meta")
    ck = HFCheckpoint(path)
    lm = ck.lm_prefix
    with torch.no_grad():
        m.embed = torch.nn.Parameter(ck.get(lm + "embed_tokens.weight").to(device), requires_grad=False)
        m.lm_head = torch.nn.Parameter(ck.get("lm_head.weight").to(device), requires_grad=False)
        m.norm.to_empty(device=device)
        m.norm.load(lambda n: ck.get(lm + "norm." + n), keep_dtype=True)
        for i, blk in enumerate(m.layers):
            blk.to_empty(device="cpu")  # untouched pages: no RSS until written
            files = _expert_files(path, i)
            hit = all(fn.exists() for fn in files)
            if hit:  # expert stacks from the raw cache (written once, below), not 1.6 GB of private RAM per layer
                _map_experts(blk.ffn, files)
                blk.ffn.load = _cached_moe_load(blk.ffn)
            blk.load(lambda n, i=i: ck.get(f"{lm}layers.{i}.{n}"), {}, spec.layers[i], keep_dtype=True)
            if not hit:
                files[0].parent.mkdir(parents=True, exist_ok=True)
                for t, fn in zip((blk.ffn.gate, blk.ffn.up, blk.ffn.down), files):
                    tmp = fn.with_suffix(".tmp")
                    t.data.contiguous().view(torch.int16).numpy().tofile(tmp)
                    tmp.rename(fn)
                _map_experts(blk.ffn, files)  # drop the private copy right away
            for name, p in blk.named_parameters():
                if name not in ("ffn.gate", "ffn.up", "ffn.down"):
                    p.data = p.data.to(device)
            f = blk.ffn
            E = f.E
            _SHARED[f.gate.data_ptr()] = (f.gate.data[E].to(device), f.up.data[E].to(device), f.down.data[E].to(device))
    _drop_page_cache(path.glob("*.safetensors"))  # cold after the load; keeps memory pressure off the user slice
    import os
    flag = os.environ.get("OOPS_PARENT_LOSSLESS", "")
    if flag and flag not in ("0", "off", "false"):   # opt-in lossless expert streaming (docs/lossless_stream.md)
        from oops.lossless.stream import ExpertLossless, store_dir
        el = ExpertLossless(store_dir(flag, path.name), len(m.layers))
        for i, blk in enumerate(m.layers):
            _LL[blk.ffn.gate.data_ptr()] = (el, i)
        print(f"parent: lossless expert streaming from {store_dir(flag, path.name)}", flush=True)
    rd = {getattr(b.mixer, "rotary_dim", 0) for b in m.layers} - {0}
    m._inv_freq = {r: 1.0 / (cfg.rope_theta ** (torch.arange(0, r, 2, dtype=torch.float32, device=device) / r))
                   for r in rd}
    return m


def _copy_row(st, src: int, dst: int, n: int):
    for s in st.layers:
        if s is None:
            continue
        if hasattr(s, "k"):
            s.k[dst, :, :n] = s.k[src, :, :n]
            s.v[dst, :, :n] = s.v[src, :, :n]
        else:
            s.conv[dst] = s.conv[src]
            s.ssm[dst] = s.ssm[src]
    st.lengths[dst] = st.lengths[src]


try:
    from .eval_backend import OOpSModel
except Exception:  # noqa: BLE001
    OOpSModel = object


class ChunkBudget(Exception):
    """Raised between generation groups once the lock-hold budget is used (results so far are cached)."""


@dataclass
class ParentMoEModel(OOpSModel):
    gen_batch: int = 32
    stream_min: int = 4096
    state_budget_gb: float = 11.0
    max_batch: int = 192
    token_budget: int = 32768
    budget_s: float = 0.0  # > 0: raise ChunkBudget between groups after this many seconds
    partial_cache: str | None = None
    stats: dict = field(default_factory=lambda: dict(forward_tokens=0, generated_tokens=0, gen_steps=0,
                                                     gen_accepted=0))

    def __post_init__(self):
        from transformers import AutoTokenizer
        from oops.eval.model import hash_weights
        self.torch = torch
        STREAM_MIN[0] = self.stream_min
        self.name = self.name or f"{Path(self.path).name}@bf16-offload"
        self.dtype = "bf16 (experts in host RAM)"
        self.tok = AutoTokenizer.from_pretrained(self.path)
        t0 = time.time()
        self.ref = load_offloaded(self.path)
        self._t_start = time.time()
        print(f"parent loaded in {time.time() - t0:.0f}s", flush=True)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.doc_start = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id
        self._fp = hashlib.sha256(f"{BACKEND_VERSION}|{hash_weights(self.path)}|torch{torch.__version__}".encode()
                                  ).hexdigest()[:24]
        pc = Path(self.partial_cache or (Path(__file__).resolve().parents[2] / "data/evals/cache"))
        pc.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(pc / f"partial_{self._fp}.sqlite")
        self.db.execute("create table if not exists c (k text primary key, v text)")

    def fingerprint(self) -> str:
        return self._fp

    def _score(self, seqs, cands=None):
        from . import fast_moe  # noqa: F401
        old, STREAM_MIN[0] = STREAM_MIN[0], min(STREAM_MIN[0], 2048)  # scoring: big batches -> stream the experts
        try:
            with R.use(moe="offload"):
                return super()._score(seqs, cands)
        finally:
            STREAM_MIN[0] = old

    @staticmethod
    def _key(rq) -> str:
        return hashlib.sha256(("gen3" + json.dumps(asdict(rq), sort_keys=True)).encode()).hexdigest()  # gen2: after the prefix-path fix

    def generate(self, requests):
        from oops.eval.model import cut_at_stop
        out: list = [None] * len(requests)
        keys = [self._key(r) for r in requests]
        for i, k in enumerate(keys):
            row = self.db.execute("select v from c where k = ?", (k,)).fetchone()
            if row:
                out[i] = json.loads(row[0])
        todo = [i for i in range(len(requests)) if out[i] is None]
        encs = {i: self.enc(requests[i].context)[-(self.max_length - requests[i].max_new_tokens):] for i in todo}
        todo.sort(key=lambda i: (requests[i].max_new_tokens, len(encs[i]), encs[i]))
        groups, cur = [], []
        for i in todo:  # same (max_new_tokens, stop) per group
            if cur and (requests[cur[0]].max_new_tokens, requests[cur[0]].stop) != (requests[i].max_new_tokens,
                                                                                 requests[i].stop):
                groups.append(cur)
                cur = []
            cur.append(i)
        if cur:
            groups.append(cur)
        for grp_all in groups:
            n_new = requests[grp_all[0]].max_new_tokens
            for a, b in self._batches([encs[i] for i in grp_all], n_new):
                grp = grp_all[a:b]
                if self.budget_s and time.time() - self._t_start > self.budget_s:
                    raise ChunkBudget()
                t0 = time.time()
                texts = self._gen_group([encs[i] for i in grp], [requests[i] for i in grp])
                print(f"  [parent gen] {len(grp)} rows, ctx {len(encs[grp[0]])}..{len(encs[grp[-1]])}, "
                      f"{time.time() - t0:.0f}s", flush=True)
                for i, t in zip(grp, texts):
                    if getattr(requests[i], "strip_think", False):
                        t = _visible(t, bool(getattr(requests[i], "think_prefix", False)))
                    out[i] = cut_at_stop(t, tuple(requests[i].stop))
                    self.db.execute("insert or replace into c values (?, ?)", (keys[i], json.dumps(out[i])))
                self.db.commit()
        return out

    def _batches(self, encs, n_new):
        """Mega-batches of length-sorted requests; size from the GPU state budget (GDN fp32 state + KV per row)."""
        sp = self.ref.spec
        gdn = sum(1 for ly in sp.layers if ly.mixer.op == "GatedDeltaNet")
        att = len(sp.layers) - gdn
        hp = next(ly.mixer.hp for ly in sp.layers if ly.mixer.op == "GatedDeltaNet")
        ha = next(ly.mixer.hp for ly in sp.layers if ly.mixer.op != "GatedDeltaNet")
        per_row_fixed = gdn * hp["n_v"] * hp["d_k"] * hp["d_v"] * 4
        per_tok = att * 2 * ha["n_kv"] * ha["d_h"] * 2
        out, i = [], 0
        while i < len(encs):
            B = self.max_batch
            while B > 1:
                L = max(len(e) for e in encs[i:i + B]) + n_new + 2
                if B * (per_row_fixed + per_tok * L) <= self.state_budget_gb * 1e9:
                    break
                B = max(1, B * 3 // 4)
            out.append((i, min(len(encs), i + B)))
            i += B
        return out

    @torch.no_grad()
    def _gen_group(self, ids_list, reqs):
        """Lock-step greedy decoding of B rows: shared prefix once (row 0, copied), the common aligned part for all
        rows in token chunks (B*C <= token_budget; >= stream_min tokens stream the experts to the GPU), then one
        token per row per step: forced prompt tokens until a row's prompt is consumed, then its own greedy tokens.
        Finished rows keep consuming a pad token (their outputs are ignored) so every step uses all rows."""
        ref, dev = self.ref, "cuda"
        B = len(ids_list)
        eos = self.tok.eos_token_id
        ends = [{eos} | ({self.tok.convert_tokens_to_ids(x) for x in _THINK_END} if getattr(r, "think_prefix", False)
                         else set()) for r in reqs]
        stops = [tuple(r.stop) for r in reqs]
        vis = [(lambda t, fz=bool(getattr(r, "think_prefix", False)): _visible(t, fz))
               if getattr(r, "strip_think", False) else (lambda t: t) for r in reqs]
        n_new = [r.max_new_tokens for r in reqs]
        L0 = min(len(x) for x in ids_list)
        P = 0
        while P < L0 - 1 and all(x[P] == ids_list[0][P] for x in ids_list):
            P += 1
        steps_max = max(len(x) for x in ids_list) - L0 + max(n_new) + 2
        max_len = L0 + steps_max + 1
        from . import fast_moe  # noqa: F401  (registers attn_prefill impl "memeff")
        with R.use(moe="offload", attn_prefill="memeff", attn_decode="memeff"):
            st = ref.new_state(B, max_len, mtp=False)
            if B > 1 and P >= 32:
                C = self.token_budget
                for a in range(0, P, C):
                    ref(torch.tensor([ids_list[0][a:min(P, a + C)]], device=dev), st, rows=[0], logits="none")
                for r in range(1, B):
                    _copy_row(st, 0, r, P)
                a0 = P
            else:
                a0 = 0
            C = max(1, self.token_budget // B)
            if L0 - 1 > a0:
                ids_al = torch.tensor([x[a0:L0 - 1] for x in ids_list], device=dev)
                for a in range(0, ids_al.shape[1], C):
                    ref(ids_al[:, a:a + C], st, logits="none")
            # ragged prompt tails: one forward per row (rows=[r]) instead of forced lock-step tokens (the lock-step
            # costs a full 40-layer CPU-expert step per tail token: hours at 32k)
            for r in range(B):
                tail = ids_list[r][L0 - 1:len(ids_list[r]) - 1]
                for a in range(0, len(tail), self.token_budget):
                    ref(torch.tensor([tail[a:a + self.token_budget]], device=dev), st, rows=[r], logits="none")
            cur = [len(x) - 1 for x in ids_list]    # next prompt index to feed: every row's last prompt token
            gen = [[] for _ in range(B)]
            done = [False] * B
            step = 0
            while not all(done):
                x = []
                for r in range(B):
                    ids = ids_list[r]
                    x.append(ids[cur[r]] if cur[r] < len(ids) else (gen[r][-1] if gen[r] else self.pad_id))
                lg = ref(torch.tensor(x, device=dev)[:, None], st, logits="last").logits[:, -1]
                nxt = lg.argmax(-1).tolist()
                step += 1
                for r in range(B):
                    if done[r]:
                        continue
                    cur[r] += 1
                    if cur[r] >= len(ids_list[r]):          # the prompt is consumed: this step's output is generated
                        gen[r].append(nxt[r])
                        if nxt[r] in ends[r] or len(gen[r]) >= n_new[r]:
                            done[r] = True
                if step % 8 == 0:
                    for r in range(B):
                        if not done[r] and gen[r] and stops[r] and any(
                                s_ in vis[r](self.tok.decode(gen[r], skip_special_tokens=True)) for s_ in stops[r]):
                            done[r] = True
                self.stats["gen_steps"] += 1
        texts = []
        for r in range(B):
            t = gen[r]
            cut = [i for i, x in enumerate(t) if x in ends[r]]
            if cut:
                t = t[:cut[0]]
            self.stats["generated_tokens"] += len(t)
            texts.append(self.tok.decode(t, skip_special_tokens=True))
        return texts
