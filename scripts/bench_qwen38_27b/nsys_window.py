"""Kernel census of the decode window of an nsys sqlite: tg -> after the last mul_mat_q (prefill) kernel;
v5 -> the last forward pass (after the 49th-last gated_delta_net kernel). Prints % of window GPU time per kernel."""
import sqlite3, sys, re, collections
db, mode = sys.argv[1], sys.argv[2]
c = sqlite3.connect(db)
rows = c.execute("select k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ,k.blockX from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id order by k.start").fetchall()
short = lambda n: re.sub(r"<.*", "", re.sub(r"\(.*", "", n)).replace("void ", "").strip()
if mode == "tg":
    t0 = max(r[1] for r in rows if short(r[2]) == "mul_mat_q")
else:
    g = [r for r in rows if short(r[2]).startswith("gated_delta_net")]
    t0 = g[-49][1]
w = [r for r in rows if r[0] >= t0]
tot = sum(r[1]-r[0] for r in w); span = w[-1][1] - w[0][0]
agg = collections.defaultdict(lambda: [0, 0])
for r in w:
    n = short(r[2])
    if n == "mul_mat_vec_q":  # template args carry ncols_dst / type
        m = re.search(r"mul_mat_vec_q<\(ggml_type\)(\d+), (\d+)", r[2]); n += f"<type{m.group(1)},ncols{m.group(2)}>" if m else ""
    agg[n][0] += r[1]-r[0]; agg[n][1] += 1
print(f"{db}: window kernels {len(w)}, kernel time {tot/1e6:.2f} ms, span {span/1e6:.2f} ms")
for n, (t, k) in sorted(agg.items(), key=lambda x: -x[1][0])[:int(sys.argv[3]) if len(sys.argv) > 3 else 25]:
    print(f"  {t/tot*100:5.1f}%  {k:6d}  {n}")
