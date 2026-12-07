#!/bin/bash
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
PY="/u/proj/oops/.venv/bin/python -I scen.py"
A='"gpu":["INSITU",{"eta_stream":0.88}],"P":{"page":0,"attn_eff":0.87,"verify":1.5'
$PY S0_theirs '{}' > log_S0 2>&1 &
$PY S1_meas4 '{"gpu":["MEAS4"]}' > log_S1 2>&1 &
$PY S2_measall '{"gpu":["MEASALL"],"P":{"attn_eff":0.87}}' > log_S2 2>&1 &
$PY S3_insitu '{"gpu":["INSITU"],"P":{"page":0,"attn_eff":0.87}}' > log_S3 2>&1 &
$PY S4_anchor "{$A}}" > log_S4 2>&1 &
$PY S5_anchor_int3 "{$A,\"dec3\":22}}" > log_S5 2>&1 &
# sensitivities around S4 (main + Pool)
N=main,Pool
$PY s_moe08 "{$A,\"moe_eff\":0.8}}" $N > log_s1 2>&1 &
$PY s_moe067 "{$A,\"moe_eff\":0.67}}" $N > log_s2 2>&1 &
$PY s_ver0 "{$A,\"verify\":0}}" $N > log_s3 2>&1 &
$PY s_ver3 "{$A,\"verify\":3}}" $N > log_s4 2>&1 &
$PY s_acc071 "{$A,\"a1\":0.71}}" $N > log_s5 2>&1 &
$PY s_decay08 "{$A,\"decay\":0.8}}" $N > log_s6 2>&1 &
$PY s_acc088 "{$A,\"a1\":0.907}}" $N > log_s7 2>&1 &
$PY s_attn06 "{$A,\"attn_eff\":0.6}}" $N > log_s8 2>&1 &
$PY s_attn05 "{$A,\"attn_eff\":0.5}}" $N > log_s9 2>&1 &
$PY s_sync39 '{"gpu":["INSITU",{"eta_stream":0.88,"t_sync":3.9e-6}],"P":{"page":0,"attn_eff":0.87,"verify":1.5}}' $N > log_s10 2>&1 &
$PY s_task2 '{"gpu":["INSITU",{"eta_stream":0.88,"t_task":2.0e-6}],"P":{"page":0,"attn_eff":0.87,"verify":1.5}}' $N > log_s11 2>&1 &
$PY s_union1 "{$A,\"union_corr\":1.0}}" $N > log_s12 2>&1 &
$PY s_crit5 "{$A,\"crit_us\":5}}" $N > log_s13 2>&1 &
$PY s_crit20 "{$A,\"crit_us\":20}}" $N > log_s14 2>&1 &
$PY s_nopregate "{$A,\"force\":{\"pregate\":false}}}" main > log_s15 2>&1 &
$PY s_fp32state "{$A,\"force\":{\"state_bf16\":false}}}" main > log_s16 2>&1 &
$PY s_page64 "{\"gpu\":[\"INSITU\",{\"eta_stream\":0.88}],\"P\":{\"page\":65536,\"attn_eff\":0.87,\"verify\":1.5}}" $N > log_s17 2>&1 &
$PY s_dec3 "{$A,\"dec3\":22}}" $N > log_s18 2>&1 &
$PY S6_pess '{"gpu":["INSITU",{"eta_stream":0.88,"t_sync":2.0e-6}],"P":{"page":0,"attn_eff":0.7,"verify":1.5,"moe_eff":0.8,"dec3":22,"decay":0.8}}' > log_S6 2>&1 &
wait
