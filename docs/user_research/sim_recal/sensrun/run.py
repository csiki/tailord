import sys, os, json, shutil, subprocess
S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(S, "profiling")); sys.path.insert(0, S)
os.chdir(os.path.join(S, "profiling"))
import mk_opt, argparse
res = os.path.join(S, "profiling", "results")
mode = sys.argv[1]
hm = os.path.join(res, "hw_measured.json")
if mode == "measured":
    json.dump({"gpu": dict(eta_stream=930/1008, cap_sm=52.8e9, t_sync=1.37e-6, t_task=1.1e-6, clock_hz=2.025e9,
                           tc_flops_fp32acc=83.85e12, cuda_flops=37.35e12)}, open(hm, "w"))
elif os.path.exists(hm):
    os.remove(hm)
a = argparse.Namespace(model=sys.argv[2], ctx=131072, units=(int(sys.argv[3]) or None), procs=19)
mk_opt.sens(a)
shutil.copy(os.path.join(res, f"sens_{a.model}.json"), os.path.join(S, "out", f"sens_{mode}_{a.model}_u{sys.argv[3]}.json"))
if os.path.exists(hm): os.remove(hm)
