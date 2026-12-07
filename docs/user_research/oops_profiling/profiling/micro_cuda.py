"""Hardware-pipe microbenchmarks in CUDA C (torch load_inline; needs nvcc on the 3090 Ti box).
Things Triton cannot pin down exactly: per-instruction throughput, latency ladder, pipe concurrency.

  timers    %globaltimer resolution, SM clock = d(clock64)/d(globaltimer)
  latency   pointer chase: L1 / L2 / DRAM load-to-use latency (cycles), footprint sweep
  smem      shared-memory bandwidth vs stride (bank conflicts)
  mma       mma.sync m16n8k16 bf16->f32, f16->f32, f16->f16, s8 m16n8k32 ->s32: TFLOPs per SM vs warps/SM, ILP
  alu       FFMA, HFMA2, IMAD, LOP3, SHF, PRMT, I2F, MUFU.EX2: ops/clk/SM  (dequant & activation costs)
  mix       two warp roles in one CTA (A: mma|ffma|ldg|lop|ex2, B: same): measured concurrency of pipes
            -> fit of sim3's issue model (iss_cuda, iss_tc, iss_byte) and the tc||cuda||dram overlap claim
"""
import argparse, itertools, os
import torch
from torch.utils.cpp_extension import load_inline
from common import Writer, env_record, NVML, Nvml

SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ unsigned long long gtimer(){unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)); return t;}
__device__ __forceinline__ unsigned smid(){unsigned s; asm volatile("mov.u32 %0, %%smid;":"=r"(s)); return s;}

// ---------------------------------------------------------------- timers
__global__ void k_timers(long long* out, int n){
  unsigned long long g0=gtimer(), last=g0, mind=~0ull; long long c0=clock64();
  for(int i=0;i<n;i++){unsigned long long g=gtimer(); if(g!=last){ if(g-last<mind) mind=g-last; last=g;}}
  out[0]=mind; out[1]=gtimer()-g0; out[2]=clock64()-c0;
}

// ---------------------------------------------------------------- pointer chase
__global__ void k_chase(const unsigned* __restrict__ nxt, int n, unsigned* sink, long long* cyc){
  unsigned p=0;
  for(int i=0;i<1024;i++) p=nxt[p];               // warm (TLB, caches as applicable)
  long long c0=clock64();
  for(int i=0;i<n;i++) p=nxt[p];
  long long c1=clock64();
  sink[0]=p; cyc[0]=c1-c0;
}
__global__ void k_chase_cg(const unsigned* __restrict__ nxt, int n, unsigned* sink, long long* cyc){
  unsigned p=0;
  for(int i=0;i<1024;i++) p=__ldcg(nxt+p);
  long long c0=clock64();
  for(int i=0;i<n;i++) p=__ldcg(nxt+p);        // bypass L1: L2 / DRAM latency
  long long c1=clock64();
  sink[0]=p; cyc[0]=c1-c0;
}

// ---------------------------------------------------------------- shared memory
__global__ void k_smem(int iters, int stride, float* sink, long long* cyc){
  extern __shared__ float4 sm[];
  int n = 1024*6;                                   // 96 KB
  for(int i=threadIdx.x;i<n;i+=blockDim.x) sm[i]=make_float4(i,i,i,i);
  __syncthreads();
  float4 a=make_float4(0,0,0,0);
  int idx = (threadIdx.x*stride) % n;
  long long c0=clock64();
  for(int i=0;i<iters;i++){ float4 v=sm[idx]; a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w; idx=(idx+blockDim.x*stride+1)%n; }
  __syncthreads();
  long long c1=clock64();
  if(a.x==-1) sink[0]=a.y+a.z+a.w;
  if(threadIdx.x==0) cyc[blockIdx.x]=c1-c0;
}

// ---------------------------------------------------------------- work kernels (one role)
#define MMA_BF16(c,a,b) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
  : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]))
#define MMA_F16F32(c,a,b) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
  : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]))
#define MMA_F16F16(h,a,b) asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" \
  : "+r"(h[0]),"+r"(h[1]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]))
#define MMA_S8(ci,a,b) asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
  : "+r"(ci[0]),"+r"(ci[1]),"+r"(ci[2]),"+r"(ci[3]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]))

// type: 0 mma bf16->f32, 1 mma f16->f32, 2 mma f16->f16, 3 mma s8, 4 FFMA, 5 HFMA2, 6 IMAD, 7 LOP3+SHF (dequant-like),
//       8 PRMT, 9 I2F, 10 MUFU.EX2, 11 LDG stream (128-bit, .cg), 12 LDS
// returns a value so nothing is dead-code eliminated
__device__ __forceinline__ float work(int type, int iters, const int4* __restrict__ buf, size_t buf_n, int wid, int nw){
  unsigned a[4]={threadIdx.x,threadIdx.x*3u,threadIdx.x*5u,threadIdx.x*7u}, b[2]={threadIdx.x*11u,threadIdx.x*13u};
  float acc=0.f;
  switch(type){
  case 0: case 1: { float c0[4]={0},c1[4]={0},c2[4]={0},c3[4]={0};
    for(int i=0;i<iters;i++){ if(type==0){MMA_BF16(c0,a,b);MMA_BF16(c1,a,b);MMA_BF16(c2,a,b);MMA_BF16(c3,a,b);}
                              else{MMA_F16F32(c0,a,b);MMA_F16F32(c1,a,b);MMA_F16F32(c2,a,b);MMA_F16F32(c3,a,b);} }
    acc=c0[0]+c1[1]+c2[2]+c3[3]; break; }
  case 2: { unsigned h0[2]={0},h1[2]={0},h2[2]={0},h3[2]={0};
    for(int i=0;i<iters;i++){MMA_F16F16(h0,a,b);MMA_F16F16(h1,a,b);MMA_F16F16(h2,a,b);MMA_F16F16(h3,a,b);}
    acc=(float)(h0[0]^h1[1]^h2[0]^h3[1]); break; }
  case 3: { int c0[4]={0},c1[4]={0},c2[4]={0},c3[4]={0};
    for(int i=0;i<iters;i++){MMA_S8(c0,a,b);MMA_S8(c1,a,b);MMA_S8(c2,a,b);MMA_S8(c3,a,b);}
    acc=(float)(c0[0]+c1[1]+c2[2]+c3[3]); break; }
  case 4: { float x[8]; for(int j=0;j<8;j++) x[j]=threadIdx.x+j;
    for(int i=0;i<iters;i++){
      #pragma unroll
      for(int j=0;j<8;j++) x[j]=fmaf(x[j],1.0001f,0.5f);}
    for(int j=0;j<8;j++) acc+=x[j]; break; }
  case 5: { __half2 x[8]; for(int j=0;j<8;j++) x[j]=__floats2half2_rn(threadIdx.x,j);
    __half2 m=__floats2half2_rn(1.0001f,1.0001f), c=__floats2half2_rn(.5f,.5f);
    for(int i=0;i<iters;i++){
      #pragma unroll
      for(int j=0;j<8;j++) x[j]=__hfma2(x[j],m,c);}
    for(int j=0;j<8;j++) acc+=__low2float(x[j]); break; }
  case 6: { unsigned x[8]; for(int j=0;j<8;j++) x[j]=threadIdx.x+j;
    for(int i=0;i<iters;i++){
      #pragma unroll
      for(int j=0;j<8;j++) x[j]=x[j]*2654435761u+j;}
    for(int j=0;j<8;j++) acc+=x[j]; break; }
  case 7: { unsigned x[8]; for(int j=0;j<8;j++) x[j]=threadIdx.x*j;
    for(int i=0;i<iters;i++){
      #pragma unroll
      for(int j=0;j<8;j++) x[j]=((x[j]>>3)&0x07070707u)^(x[j]<<1);}   // ~2 LOP3/SHF per element: bit-plane extract
    for(int j=0;j<8;j++) acc+=x[j]; break; }
  case 8: { unsigned x[8]; for(int j=0;j<8;j++) x[j]=threadIdx.x*j;
    for(int i=0;i<iters;i++){
      #pragma unroll
      for(int j=0;j<8;j++) x[j]=__byte_perm(x[j],x[(j+1)&7],0x5140);}
    for(int j=0;j<8;j++) acc+=x[j]; break; }
  case 9: { int x[8]; float f[8]; for(int j=0;j<8;j++){x[j]=threadIdx.x*j; f[j]=0;}
    for(int i=0;i<iters;i++){
      #pragma unroll
      for(int j=0;j<8;j++){ f[j]+= (float)(x[j]^i); }}
    for(int j=0;j<8;j++) acc+=f[j]; break; }
  case 10: { float x[8]; for(int j=0;j<8;j++) x[j]=threadIdx.x*1e-3f+j;
    for(int i=0;i<iters;i++){
      #pragma unroll
      for(int j=0;j<8;j++) x[j]=exp2f(-x[j]);}
    for(int j=0;j<8;j++) acc+=x[j]; break; }
  case 11: { int4 s=make_int4(0,0,0,0);
    size_t stride=(size_t)gridDim.x*nw*32, pos=((size_t)blockIdx.x*nw+wid)*32+(threadIdx.x&31);
    for(int i=0;i<iters;i++){ int4 v=__ldcg(buf+(pos%buf_n)); s.x^=v.x; s.y^=v.y; s.z^=v.z; s.w^=v.w; pos+=stride; }
    acc=(float)(s.x^s.y^s.z^s.w); break; }
  case 12: { __shared__ int4 tile[1024]; for(int i=threadIdx.x;i<1024;i+=blockDim.x) tile[i]=make_int4(i,i,i,i);
    __syncwarp(); int4 s=make_int4(0,0,0,0); int p=threadIdx.x&1023;
    for(int i=0;i<iters;i++){ int4 v=tile[p]; s.x^=v.x; s.w^=v.w; p=(p+32)&1023; }
    acc=(float)(s.x^s.w); break; }
  }
  return acc;
}

// warps [0,wa) run type A, warps [wa, wa+wb) run type B. Per-CTA cycle count recorded.
__global__ void k_mix(int ta, int wa, int ia, int tb, int ib, const int4* __restrict__ buf, size_t buf_n,
                      float* sink, long long* cyc, unsigned* sms){
  int w = threadIdx.x/32;
  __syncthreads();
  long long c0=clock64();
  float r = (w<wa) ? work(ta, ia, buf, buf_n, w, wa) : work(tb, ib, buf, buf_n, w-wa, blockDim.x/32-wa);
  __syncthreads();
  long long c1=clock64();
  if(r==-12345.f) sink[0]=r;
  if(threadIdx.x==0){ cyc[blockIdx.x]=c1-c0; sms[blockIdx.x]=smid(); }
}

void timers(torch::Tensor out, int n){ k_timers<<<1,1>>>(out.data_ptr<long long>(), n); }
void chase(torch::Tensor nxt, int n, torch::Tensor sink, torch::Tensor cyc, bool cg){
  if(cg) k_chase_cg<<<1,1>>>((unsigned*)nxt.data_ptr<int>(), n, (unsigned*)sink.data_ptr<int>(), cyc.data_ptr<long long>());
  else   k_chase<<<1,1>>>((unsigned*)nxt.data_ptr<int>(), n, (unsigned*)sink.data_ptr<int>(), cyc.data_ptr<long long>());
}
void smem(int blocks, int threads, int iters, int stride, torch::Tensor sink, torch::Tensor cyc){
  cudaFuncSetAttribute(k_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
  k_smem<<<blocks,threads,98304>>>(iters, stride, sink.data_ptr<float>(), cyc.data_ptr<long long>());
}
void mix(int blocks, int ta, int wa, int ia, int tb, int wb, int ib, torch::Tensor buf, torch::Tensor sink,
         torch::Tensor cyc, torch::Tensor sms){
  k_mix<<<blocks, 32*(wa+wb)>>>(ta, wa, ia, tb, ib, (const int4*)buf.data_ptr<int>(), (size_t)buf.numel()/4,
                                sink.data_ptr<float>(), cyc.data_ptr<long long>(), (unsigned*)sms.data_ptr<int>());
}
"""
CPP = """
void timers(torch::Tensor out, int n);
void chase(torch::Tensor nxt, int n, torch::Tensor sink, torch::Tensor cyc, bool cg);
void smem(int blocks, int threads, int iters, int stride, torch::Tensor sink, torch::Tensor cyc);
void mix(int blocks, int ta, int wa, int ia, int tb, int wb, int ib, torch::Tensor buf, torch::Tensor sink,
         torch::Tensor cyc, torch::Tensor sms);
"""
TYPES = ["mma_bf16_f32", "mma_f16_f32", "mma_f16_f16", "mma_s8", "ffma", "hfma2", "imad", "lop3", "prmt", "i2f",
         "ex2", "ldg", "lds"]
# work units per iteration per warp (flops for mma/fma, ops otherwise, bytes for ldg/lds)
UNITS = {0: 4 * 4096, 1: 4 * 4096, 2: 4 * 4096, 3: 4 * 8192, 4: 8 * 2 * 32, 5: 8 * 4 * 32, 6: 8 * 32, 7: 8 * 3 * 32,
         8: 8 * 32, 9: 8 * 2 * 32, 10: 8 * 32, 11: 16 * 32, 12: 16 * 32}

_mod = None


def mod():
    global _mod
    if _mod is None:
        _mod = load_inline("oops_micro", CPP, cuda_sources=SRC, functions=["timers", "chase", "smem", "mix"],
                           extra_cuda_cflags=["-O3", "-arch=sm_86", "-lineinfo"], verbose=False)
    return _mod


def gpu_time(fn):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); fn(); b.record(); b.synchronize()
    return a.elapsed_time(b) / 1e3


def run_timers():
    w = Writer("timers")
    o = torch.zeros(3, dtype=torch.int64, device="cuda")
    for _ in range(5):
        mod().timers(o, 200000)
        torch.cuda.synchronize()
        res, dg, dc = o.tolist()
        w(globaltimer_res_ns=res, sm_clock_hz=dc / (dg * 1e-9))


def run_latency():
    w = Writer("latency")
    sink = torch.zeros(1, dtype=torch.int32, device="cuda")
    cyc = torch.zeros(1, dtype=torch.int64, device="cuda")
    for kb in [4, 16, 64, 96, 128, 256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 8192, 16384, 65536, 262144, 1048576]:
        n_el = kb * 1024 // 4
        stride = 32                                   # one 128-B line per hop
        lines = max(2, n_el // stride)
        perm = torch.randperm(lines)
        nxt = torch.empty(n_el, dtype=torch.int32)
        nxt[perm * stride] = torch.roll(perm, -1).int() * stride
        nxt = nxt.cuda()
        for cg in [False, True]:
            mod().chase(nxt, 20000, sink, cyc, cg)
            torch.cuda.synchronize()
            w(footprint_kb=kb, bypass_l1=cg, cycles_per_load=cyc.item() / 20000)


def run_smem():
    w = Writer("smem")
    sink = torch.zeros(1, device="cuda")
    cyc = torch.zeros(84 * 2, dtype=torch.int64, device="cuda")
    for stride in [1, 2, 4, 8, 16, 32]:
        for threads in [256, 512, 1024]:
            iters = 4096
            mod().smem(84, threads, iters, stride, sink, cyc)
            torch.cuda.synchronize()
            c = cyc[:84].float().median().item()
            w(stride=stride, threads=threads, bytes_per_clk_sm=threads * iters * 16 / c)


def mix_run(ta, wa, ia, tb, wb, ib, blocks_per_sm=1, buf=None):
    blocks = 84 * blocks_per_sm
    sink = torch.zeros(1, device="cuda")
    cyc = torch.zeros(blocks, dtype=torch.int64, device="cuda")
    sms = torch.zeros(blocks, dtype=torch.int32, device="cuda")
    m = mod()
    m.mix(blocks, ta, wa, ia, tb, wb, ib, buf, sink, cyc, sms)          # warm
    torch.cuda.synchronize()
    with NVML.record() as nb:
        t = gpu_time(lambda: m.mix(blocks, ta, wa, ia, tb, wb, ib, buf, sink, cyc, sms))
    c = cyc.float().median().item()
    return t, c, Nvml.summarize(nb), int(torch.unique(sms).numel())


def run_pipes(quick):
    """Solo throughput of every type vs warps/SM, then all pairs A||B with fixed work -> overlap matrix."""
    buf = torch.zeros(256 * 2**20 // 4, dtype=torch.int32, device="cuda")
    w = Writer("pipe_solo")
    solo = {}
    for ty, name in enumerate(TYPES):
        for warps in ([4, 8, 16] if quick else [1, 2, 4, 8, 12, 16, 24, 32]):
            iters = 256 if ty < 4 else (2048 if ty != 11 else 512)
            t, c, clk, nsm = mix_run(ty, warps, iters, 0, 0, 0, 1, buf)
            units = UNITS[ty] * iters * warps * 84
            r = w(type=name, warps=warps, iters=iters, t_s=t, cycles=c, units_per_s=units / t,
                  units_per_clk_sm=units / 84 / c, distinct_sms=nsm, clocks=clk)
            solo[(ty, warps)] = (t, iters)
    w = Writer("pipe_mix")
    pairs = [(0, 4), (0, 7), (0, 11), (4, 11), (7, 11), (0, 10), (4, 7), (2, 7), (3, 7), (0, 12), (7, 12)]
    if not quick:
        pairs = [(a, b) for a in range(len(TYPES)) for b in range(a + 1, len(TYPES))]
    for ta, tb in pairs:
        for wa, wb in [(4, 4), (4, 8), (8, 8), (2, 6)]:
            ia = 256 if ta < 4 else (2048 if ta != 11 else 512)
            ib = 256 if tb < 4 else (2048 if tb != 11 else 512)
            ta_s, _, _, _ = mix_run(ta, wa, ia, 0, 0, 0, 1, buf)
            tb_s, _, _, _ = mix_run(tb, wb, ib, 0, 0, 0, 1, buf)
            tab, c, clk, _ = mix_run(ta, wa, ia, tb, wb, ib, 1, buf)
            # overlap: 1 = perfectly concurrent (t_ab = max), 0 = fully serialised (t_ab = sum)
            ov = (ta_s + tb_s - tab) / max(1e-12, min(ta_s, tb_s))
            w(a=TYPES[ta], b=TYPES[tb], wa=wa, wb=wb, ia=ia, ib=ib, t_a=ta_s, t_b=tb_s, t_ab=tab, overlap=ov,
              units_a=UNITS[ta] * ia * wa * 84, units_b=UNITS[tb] * ib * wb * 84, clocks=clk)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="timers,latency,smem,pipes")
    a = ap.parse_args()
    env_record()
    o = a.only.split(",")
    if "timers" in o: run_timers()
    if "latency" in o: run_latency()
    if "smem" in o: run_smem()
    if "pipes" in o: run_pipes(a.quick)
