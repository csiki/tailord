"""With HF token: re-fetch gated checkpoints from the ORIGINAL repo (not mirrors). Previous status kept as status.prev.json."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_hf as F

assert "Authorization" in F.S.headers, "no token"
F.MIRRORS = {}
ids = []
for d in sorted(F.HF.iterdir()):
    p = d / "status.json"
    if not p.exists():
        continue
    st = json.loads(p.read_text())
    s = json.dumps(st)
    if st.get("gated") not in (None, False) or "401" in s or "403" in s or st.get("mirror"):
        ids.append((d, st))
print("to refetch:", len(ids), flush=True)
def run(x):
    d, st = x
    (d / "status.prev.json").write_text(json.dumps(st))
    (d / "status.json").unlink()
    mid, msg = F.fetch_safe(st.get("id") or json.loads((d / "api.json").read_text())["id"])
    return mid, msg
with ThreadPoolExecutor(6) as ex:
    for mid, msg in ex.map(run, ids):
        print(mid, msg, flush=True)
