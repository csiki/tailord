"""Numerical correctness of the Triton op kernels vs torch references.
CPU: TRITON_INTERPRET=1 python test_kernels.py      GPU: python test_kernels.py
(Benchmarks are only meaningful if the kernels compute the right thing.)"""
import os
import torch
if os.environ.get("TRITON_INTERPRET") == "1":       # numpy>=2.5 refuses int() on 1-element arrays in the interpreter
    import triton.runtime.interpreter as _I
    _orig = _I._patch_lang_tensor

    def _patch(tensor):
        _orig(tensor)
        tensor.__index__ = lambda self: int(self.handle.data.reshape(-1)[0])
        tensor.__bool__ = lambda self: bool(self.handle.data.reshape(-1)[0])
    _I._patch_lang_tensor = _patch
import micro_ops as MO

DEV = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"


def ref_weights(fmt, w, s, cb, N, K):
    g = torch.arange(K) // 128
    if fmt == "bf16":
        return w.float()
    if fmt == "int8":
        return w.float() * s.float()[:, g]
    if fmt == "int4":
        p = w.to(torch.int32)
        q = torch.stack([p & 15, p >> 4], -1).reshape(N, K)
        return (q - 8).float() * s.float()[:, g]
    words = w.view(N, K // 32, 3).to(torch.int64) & 0xFFFFFFFF
    sh = torch.arange(32)
    bits = [(words[:, :, i, None] >> sh) & 1 for i in range(3)]
    q = (bits[0] | bits[1] << 1 | bits[2] << 2).reshape(N, K)
    if fmt == "int3":
        return (q - 4).float() * s.float()[:, g]
    return torch.gather(cb.float(), 1, q)


def test_gemv():
    N, K = 64, 256
    for fmt in ["bf16", "int8", "int4", "int3", "lut3"]:
        w, s, cb = MO.make_weights(fmt, N, K, dev=DEV)
        W = ref_weights(fmt, w.cpu(), s.cpu(), cb.cpu(), N, K)
        for n, dot, sel in [(1, 0, 0), (4, 0, 1), (3, 1, 0), (16, 1, 1)]:
            if fmt != "lut3" and sel:
                continue
            x = torch.randn(16, K, device=DEV).to(MO.TDT)
            y = torch.zeros(16, N, device=DEV)
            MO.gemv_call(fmt, w, s, cb, x, y, N, K, n, (32, 128, 4, 1, dot, sel))()
            ref = (x[:n].float().cpu() @ W.T.to(MO.TDT).float())
            err = ((y[:n].cpu() - ref).abs().max() / ref.abs().max()).item()
            assert err < 2e-2, (fmt, n, dot, sel, err)
            print(f"gemv {fmt:5s} n={n:2d} {'dot' if dot else 'fma'} sel={sel}  rel err {err:.1e}  ok")


def test_deltanet():
    hv, dk, steps = 2, 32, 3
    S0 = torch.randn(hv, dk, dk, device=DEV)
    q = torch.randn(steps, hv, dk, device=DEV)
    k = torch.nn.functional.normalize(torch.randn(steps, hv, dk, device=DEV), dim=-1)
    v = torch.randn(steps, hv, dk, device=DEV)
    ab = torch.rand(steps, hv, 2, device=DEV)
    S, o = S0.clone(), torch.empty(steps, hv, dk, device=DEV)
    MO.k_delta[(hv, 2)](S, q, k, v, ab, o, steps, DK=dk, BV=16, DV=dk, RESIDENT=1, BF16=0)
    R = S0.clone().cpu()
    for t in range(steps):
        for h in range(hv):
            kk, vv, qq = k[t, h].cpu(), v[t, h].cpu(), q[t, h].cpu()
            a, b = ab[t, h, 0].item(), ab[t, h, 1].item()
            sk = R[h].T @ kk
            R[h] = a * (R[h] - b * torch.outer(kk, sk)) + b * torch.outer(kk, vv)
            assert torch.allclose(o[t, h].cpu(), R[h].T @ qq, atol=1e-3, rtol=1e-3)
    assert torch.allclose(S.cpu(), R, atol=1e-3, rtol=1e-3)
    print("deltanet step (gated delta rule) ok")


def test_attn():
    hkv, G, HD, T = 1, 8, 128, 300
    q = torch.randn(G, HD, device=DEV).to(MO.TDT)
    kc = torch.randn(hkv, T, HD, device=DEV).to(MO.TDT)
    vc = torch.randn(hkv, T, HD, device=DEV).to(MO.TDT)
    nch, chunk = 3, 128
    R = 16
    mo = torch.empty(hkv * nch * R, device=DEV); lo = torch.empty_like(mo)
    ao = torch.empty(hkv * nch * R, HD, device=DEV); out = torch.empty(G, HD, device=DEV)
    sc = HD ** -0.5
    MO.k_attn_part[(hkv, nch)](q, kc, vc, mo, mo, mo, lo, ao, T, chunk, sc, G=G, R=R, HD=HD, BT=64, KV8=0)
    MO.k_attn_reduce[(hkv, G)](mo, lo, ao, out, nch, G=G, R=R, HD=HD)
    p = torch.softmax(q.float().cpu() @ kc[0].float().cpu().T * sc, -1)
    ref = p @ vc[0].float().cpu()
    err = (out.cpu() - ref).abs().max().item()
    assert err < 3e-2, err
    print(f"flash-decode split-K attention ok (max err {err:.1e})")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_gemv()
    test_deltanet()
    test_attn()
    print("ALL KERNEL TESTS PASS")
