from arch import memory
from quality import long_context_ok
import inherit

CONSTRAIN_PARENT = False      # set True to require derivability from inherit.PARENT within HEAL_BUDGET


def fits_and_ok(g, gpu):
    if g.E and g.K > g.E:
        return False
    if g.hkv > g.hq:
        return False
    if g.core_mp:
        import arch
        st = arch.state_bytes(g) if arch.state_resident(g, gpu) else 0
        if st + arch.core_bytes(g) > arch.ONCHIP_TOTAL:
            return False
    if g.engram_B * 1e9 > 110e9:          # fp8 table must fit in 128 GB host DDR5
        return False
    if CONSTRAIN_PARENT and not inherit.derivable(g):
        return False
    return memory(g, gpu)["fits"] and long_context_ok(g)
