"""show_tables.py <arxiv>            captions
   show_tables.py <arxiv> idx ...    full tables
   show_tables.py -s <arxiv> idx ... skeleton: header rows + row labels (first cell)"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
skel = args[0] == "-s"
if skel:
    args = args[1:]
d = Path(__file__).resolve().parents[1] / "raw/papers" / args[0]
m = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
t = json.loads((d / "tables.json").read_text())
print(f"# {args[0]} {m.get('title','?')} ({m.get('published','?')}) — {len(t)} tables")
want = [int(x) for x in args[1:]]
for x in t:
    if not want:
        print(f"[{x['idx']}] {len(x['rows'])}r {x['caption'][:230]}")
    elif x["idx"] in want:
        print(f"\n## [{x['idx']}] {x['caption'][:400]}")
        rows = x["rows"]
        if skel:
            print(" | ".join(c[:25] for c in rows[0]))
            print("rows:", " ; ".join(r[0][:30] for r in rows[1:]))
        else:
            for r in rows:
                print(" | ".join(c[:40] for c in r))
