"""oops.tools.ptx_tree on real kernels (CPU only, compile-only capture, ~10 s): moe_v2's in-kernel gate softmax
denominator (`_gate_tree_axes` reshape-sum in moe_route_kernel's 1-4 warp layouts) builds exactly the fp32 summation
tree of topk_union_kernel's tl.sum (4 warps) for T = 1, 2, 4, i.e. bit-identical gates for ALL inputs; a plain gl.sum
in the same layout does not (control: the extractor discriminates)."""
from oops.tools.ptx_tree import demo


def test_gate_tree_equal():
    r = demo(verbose=False)
    for T, x in r.items():
        assert x["gax_equal"], (T, x)
        assert not x["plain_equal"], (T, x)
        assert x["rows"] == T
