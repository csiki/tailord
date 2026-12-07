"""Program search: regularised evolution over block programs.
Fitness = validation bits/byte of a tiny byte-level LM trained on CPU, where each program gets as many
layers as fit the same full-scale RTX 3090 Ti decode-time budget (transformer seed = 4 layers).
So programs compete on quality at equal decode speed.
"""
import copy, glob, json, math, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from dsl import cost, reg_dims, seed_programs, _deps, srcs_of

torch.set_num_threads(2)
D, SEQ, BATCH, STEPS = 64, 64, 16, 1000
REF_LAYERS = 4
ACTS = ["gelu", "silu", "relu2", "tanh"]


# ------------------------------------------------------------------ data
def load_data():
    files = sorted(glob.glob("/usr/lib/python3.12/**/*.py", recursive=True))
    buf = bytearray()
    for f in files:
        try:
            buf += open(f, "rb").read()
        except OSError:
            pass
        if len(buf) > 6_000_000:
            break
    t = torch.tensor(list(buf), dtype=torch.long)
    return t[:5_500_000], t[5_500_000:]


TRAIN, VAL = load_data()


def batch(src, g):
    ix = torch.randint(0, len(src) - SEQ - 1, (BATCH,), generator=g)
    x = torch.stack([src[i:i + SEQ] for i in ix])
    y = torch.stack([src[i + 1:i + SEQ + 1] for i in ix])
    return x, y


# ------------------------------------------------------------------ executor
def prune(prog):
    """Drop instructions whose results never reach 'out'."""
    code = prog["code"]
    live = {code[-1][1]}
    keep = [len(code) - 1]
    for i in range(len(code) - 2, -1, -1):
        ins = code[i]
        if ins[1] in live:
            keep.append(i)
            live.discard(ins[1])
            live.update(srcs_of(ins))
    p = dict(prog)
    p["code"] = [code[i] for i in sorted(keep)]
    used = {ins[3] for ins in p["code"] if ins[0] == "mm"}
    p["W"] = {k: v for k, v in prog["W"].items() if k in used}
    return p


class Block(nn.Module):
    def __init__(self, prog):
        super().__init__()
        self.prog = prog
        dim = {"d": D, "w": 4 * D}
        self.W = nn.ParameterDict({k: nn.Parameter(torch.randn(dim[o], dim[i]) / math.sqrt(dim[i]))
                                   for k, (o, i) in prog["W"].items()})
        self.norm = nn.Parameter(torch.ones(D))
        dims = reg_dims(prog)
        self.ema = nn.ParameterDict()
        for n, ins in enumerate(prog["code"]):
            if ins[0] == "ema":
                self.ema[str(n)] = nn.Parameter(torch.linspace(-2, 3, dim[dims[ins[2]]]))
        self.out_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, h):
        r = {"x": F.rms_norm(h, (D,)) * self.norm}
        T = h.shape[1]
        for n, ins in enumerate(self.prog["code"]):
            op = ins[0]
            if op == "mm":
                W = self.W[ins[3]]
                r[ins[1]] = r[ins[2]] @ (W if ins[4] else W.t())
            elif op == "act":
                v = r[ins[2]]
                r[ins[1]] = {"gelu": F.gelu, "silu": F.silu, "tanh": torch.tanh,
                             "relu2": lambda z: F.relu(z) ** 2}[ins[3]](v)
            elif op == "mul":
                r[ins[1]] = r[ins[2]] * r[ins[3]]
            elif op == "add":
                r[ins[1]] = r[ins[2]] + r[ins[3]]
            elif op == "prev":
                r[ins[1]] = F.pad(r[ins[2]], (0, 0, 1, 0))[:, :-1]
            elif op == "ema":
                a = torch.sigmoid(self.ema[str(n)])                       # (C,)
                k = torch.arange(T)
                dt = (k[:, None] - k[None, :]).clamp(min=0).float()
                M = (a[:, None, None] ** dt) * (k[:, None] >= k[None, :])  # (C,T,T)
                r[ins[1]] = torch.einsum("cts,bsc->btc", M * (1 - a)[:, None, None], r[ins[2]])
            elif op == "attn":
                B, H = h.shape[0], D // 16
                q, kk, v = (r[s].view(B, T, H, 16).transpose(1, 2) for s in ins[2:5])
                o = F.scaled_dot_product_attention(q, kk, v, is_causal=True)
                r[ins[1]] = o.transpose(1, 2).reshape(B, T, D)
            elif op == "out":
                return h + self.out_scale * r[ins[1]]


class LM(nn.Module):
    def __init__(self, prog, L):
        super().__init__()
        self.emb = nn.Embedding(256, D)
        self.blocks = nn.ModuleList([Block(prog) for _ in range(L)])
        self.head = nn.Linear(D, 256, bias=False)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(F.rms_norm(h, (D,)))


def layers_for(prog):
    """Layers that fit the decode budget of REF_LAYERS transformer layers (full-scale cost model)."""
    tT = cost(seed_programs()[0], L_hint=32)["t_layer"]
    c0 = cost(prog, L_hint=32)
    if c0 is None:
        return None, None
    L_full = max(1, round(32 * tT / c0["t_layer"]))
    c = cost(prog, L_hint=L_full)
    L = max(1, min(12, round(REF_LAYERS * tT / c["t_layer"])))
    return L, c


def evaluate(prog, seed=0):
    prog = prune(prog)
    L, c = layers_for(prog)
    if L is None:
        return None
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = LM(prog, L)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=STEPS, pct_start=0.1)
    for _ in range(STEPS):
        x, y = batch(TRAIN, g)
        loss = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if not math.isfinite(loss.item()):
            return None
    gv = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        vl = sum(F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1)).item()
                 for x, y in (batch(VAL, gv) for _ in range(30))) / 30
    return dict(bpb=vl / math.log(2), L=L, t_layer_us=c["t_layer"] * 1e6, syncs=c["syncs"],
                bytes_MB=c["bytes"] / 1e6, loads=c["loads"])


# ------------------------------------------------------------------ mutation
def regs(prog):
    d = reg_dims(prog)
    return d


def mutate(prog, rng):
    for _ in range(50):
        p = copy.deepcopy(prog)
        code = p["code"]
        kind = rng.choice(["act", "transpose", "share", "insert", "insert", "delete", "mixer", "newW"])
        mm = [i for i, ins in enumerate(code) if ins[0] == "mm"]
        if kind == "act":
            ix = [i for i, ins in enumerate(code) if ins[0] == "act"]
            if not ix: continue
            i = rng.choice(ix); code[i] = ("act", code[i][1], code[i][2], rng.choice(ACTS))
        elif kind == "transpose" and mm:
            i = rng.choice(mm); ins = code[i]; code[i] = ("mm", ins[1], ins[2], ins[3], 1 - ins[4])
        elif kind == "share" and mm:
            i = rng.choice(mm); ins = code[i]; code[i] = ("mm", ins[1], ins[2], rng.choice(list(p["W"])), ins[4])
        elif kind == "newW" and mm:
            i = rng.choice(mm); ins = code[i]
            wid = f"w{rng.randrange(10**6)}"
            p["W"][wid] = (rng.choice(["d", "w"]), rng.choice(["d", "w"]))
            code[i] = ("mm", ins[1], ins[2], wid, rng.choice([0, 1]))
        elif kind == "mixer":
            ix = [i for i, ins in enumerate(code) if ins[0] in ("attn", "ema", "prev")]
            if not ix: continue
            i = rng.choice(ix); ins = code[i]
            src = ins[2]
            code[i] = rng.choice([("ema", ins[1], src), ("prev", ins[1], src), ("attn", ins[1], src, src, src)])
        elif kind == "delete":
            ix = [i for i, ins in enumerate(code[:-1])]
            i = rng.choice(ix); ins = code[i]
            src = ins[2]
            dst = ins[1]
            del code[i]
            for j in range(i, len(code)):
                c = list(code[j])
                for k in range(2, len(c)):
                    if c[k] == dst and code[j][0] != "mm" or (code[j][0] == "mm" and k == 2 and c[k] == dst):
                        c[k] = src
                code[j] = tuple(c)
        elif kind == "insert":
            d = regs(p)
            if d is None: continue
            i = rng.randrange(0, len(code))           # insert before instruction i
            avail = list(regs(dict(p, code=code[:i] + [("out", "x")])).keys())
            a = rng.choice(avail); b = rng.choice(avail)
            new = f"r{rng.randrange(10**6)}"
            op = rng.choice(["mm", "mm", "act", "mul", "add", "prev", "ema"])
            if op == "mm":
                wid = rng.choice(list(p["W"]) + ["NEW"])
                if wid == "NEW":
                    wid = f"w{rng.randrange(10**6)}"; p["W"][wid] = (rng.choice(["d", "w"]), rng.choice(["d", "w"]))
                ins = ("mm", new, a, wid, rng.choice([0, 1]))
            elif op == "act":
                ins = ("act", new, a, rng.choice(ACTS))
            elif op in ("mul", "add"):
                ins = (op, new, a, b)
            else:
                ins = (op, new, a)
            code.insert(i, ins)
            # route one later use of `a` (or the output) through the new register
            later = [j for j in range(i + 1, len(code)) if a in code[j][1:] or code[j][0] == "out"]
            j = rng.choice(later)
            c = list(code[j])
            pos = [k for k in range(1, len(c)) if c[k] == a and not (code[j][0] != "out" and k == 1)] or \
                  ([1] if code[j][0] == "out" else [])
            if not pos: continue
            if code[j][0] == "out":
                c[1] = new
            else:
                c[rng.choice(pos)] = new
            code[j] = tuple(c)
        else:
            continue
        p["W"] = {k: v for k, v in p["W"].items() if any(ins[0] == "mm" and ins[3] == k for ins in code)}
        if reg_dims(p) is None:
            continue
        pp = prune(p)
        if reg_dims(pp) is None or len(pp["code"]) < 2 or len(pp["code"]) > 24 or not pp["W"]:
            continue
        if cost(pp, 32) is None:
            continue
        p["name"] = prog.get("name", "p").split("+")[0] + "+m"
        return pp
    return None


def run(gens=40, pop_size=10, seed=0, out="evo_log.jsonl"):
    rng = random.Random(seed)
    pop = []
    log = open(out, "a")
    for p in seed_programs():
        r = evaluate(p)
        pop.append((p, r))
        log.write(json.dumps(dict(gen=0, prog=p, res=r)) + "\n"); log.flush()
        print(f"seed {p['name']:12s} L={r['L']} bpb={r['bpb']:.4f} t_layer={r['t_layer_us']:.1f}us", flush=True)
    while len(pop) < pop_size:
        par = rng.choice(pop)[0]
        c = mutate(par, rng)
        if c is None: continue
        r = evaluate(c)
        if r is None: continue
        pop.append((c, r))
        log.write(json.dumps(dict(gen=0, prog=c, res=r)) + "\n"); log.flush()
    for gen in range(1, gens + 1):
        cand = rng.sample(pop, 3)
        par = min(cand, key=lambda z: z[1]["bpb"])[0]
        c = mutate(par, rng)
        if c is None: continue
        t0 = time.time()
        r = evaluate(c)
        if r is None: continue
        pop.append((c, r))
        elite = sorted(pop, key=lambda z: z[1]["bpb"])[:2]   # regularised evolution, but keep 2 elites
        for k, z in enumerate(pop):
            if all(z is not e_ for e_ in elite):
                pop.pop(k)
                break
        best = min(pop, key=lambda z: z[1]["bpb"])
        log.write(json.dumps(dict(gen=gen, prog=c, res=r)) + "\n"); log.flush()
        print(f"gen {gen:3d} child bpb={r['bpb']:.4f} L={r['L']} t={r['t_layer_us']:.0f}us "
              f"({time.time()-t0:.0f}s) | best {best[1]['bpb']:.4f} {best[0].get('name')}", flush=True)


if __name__ == "__main__":
    run(gens=int(sys.argv[1]) if len(sys.argv) > 1 else 40)
