"""Bytes read per decoded token for a qwen35 GGUF: all tensors except the MTP block (blk.<n_layer-1> when nextn=1)
and token_embd (one row read) -- output.weight counted (untied). Also prints MTP-block bytes and per-type breakdown."""
import sys, collections
sys.path.insert(0, "/u/proj/oops/third_party/llama.cpp/gguf-py")
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
f = {k: v for k, v in r.fields.items()}
nl = int(f["qwen35.block_count"].parts[-1][0]); nn = int(f["qwen35.nextn_predict_layers"].parts[-1][0])
mtp = {f"blk.{i}." for i in range(nl - nn, nl)}
w = m = e = 0; by = collections.Counter()
for t in r.tensors:
    n = int(t.n_bytes)
    if any(t.name.startswith(p) for p in mtp): m += n
    elif t.name == "token_embd.weight": e += n
    else: w += n; by[t.tensor_type.name] += n
names = {t.name for t in r.tensors}
print(f"{sys.argv[1].split('/')[-1]}: decode_weights={w/1e9:.3f} GB  mtp_block={m/1e9:.3f} GB  token_embd={e/1e9:.3f} GB  output_tied={'output.weight' not in names}")
print("  by type:", {k: round(v/1e9, 3) for k, v in by.most_common()})
