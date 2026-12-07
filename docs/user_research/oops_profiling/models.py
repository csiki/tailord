"""Reference architectures (configs from their HF config.json)."""
from arch import Genome

QWEN3_NEXT_80B = Genome(  # verified against Qwen/Qwen3-Next-80B-A3B-Instruct config.json
    name="Qwen3-Next-80B-A3B", d=2048, n_units=12, r=3, hq=16, hkv=2, hd=256, attn_gate=True,
    hk=16, hv=32, dk=128, E=512, K=10, f=512, fs=512, vocab=151936)

QWEN3_30B_A3B = Genome(
    name="Qwen3-30B-A3B", d=2048, n_units=48, r=0, hq=32, hkv=4, hd=128, attn_gate=False,
    E=128, K=8, f=768, fs=0, vocab=151936)

QWEN3_8B = Genome(
    name="Qwen3-8B", d=4096, n_units=36, r=0, hq=32, hkv=8, hd=128, attn_gate=False,
    E=0, f_dense=12288, vocab=151936)

QWEN3_4B = Genome(
    name="Qwen3-4B", d=2560, n_units=36, r=0, hq=32, hkv=8, hd=128, attn_gate=False,
    E=0, f_dense=9728, vocab=151936)

QWEN3_1_7B = Genome(
    name="Qwen3-1.7B", d=2048, n_units=28, r=0, hq=16, hkv=8, hd=128, attn_gate=False,
    E=0, f_dense=6144, vocab=151936)

GPT_OSS_20B = Genome(
    name="gpt-oss-20b", d=2880, n_units=24, r=0, hq=64, hkv=8, hd=64, attn_gate=False,
    window=128, alt_local=True, E=32, K=4, f=2880, fs=0, vocab=201088,
    wbits=4, attn_bits=16, head_bits=8)

REFERENCES = [QWEN3_1_7B, QWEN3_4B, QWEN3_8B, QWEN3_30B_A3B, GPT_OSS_20B, QWEN3_NEXT_80B]
