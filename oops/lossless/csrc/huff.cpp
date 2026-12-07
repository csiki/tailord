// Lossless bf16 codec (CPU side): per-segment canonical Huffman code for the 8-bit exponent, sign+mantissa raw.
// Layout (see oops/lossless/codec.py): symbols are cut into groups of G = L*S; inside group g, lane j owns the
// symbols i = g*G + s*L + j (s = 0..S-1), so a GPU program decodes one group with L lanes in lock-step and every
// step stores L consecutive outputs (coalesced). The lanes' bit streams are concatenated (lane 0, 1, ...) MSB-first
// in 32-bit words; each group starts on a word boundary. lane_len [ng*L] (uint16, bits) + goff [ng+1] (int64, bits).
#include <torch/extension.h>
#include <omp.h>
#include <cstdint>
#include <vector>

static inline int64_t n_groups(int64_t N, int64_t G) { return (N + G - 1) / G; }

// Pass 1: lane lengths in bits and per-group bits (word padded) -> returns (lane_len int32 [ng*L], gbits int64 [ng])
std::vector<torch::Tensor> enc_sizes(torch::Tensor x, torch::Tensor lens, int64_t L, int64_t S, int64_t threads) {
    TORCH_CHECK(x.scalar_type() == torch::kInt16 && x.is_contiguous());
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.data_ptr<int16_t>());
    const uint8_t* lp = lens.data_ptr<uint8_t>();
    int64_t N = x.numel(), G = L * S, ng = n_groups(N, G);
    auto ll = torch::zeros({ng * L}, torch::kInt32);
    auto gb = torch::zeros({ng}, torch::kInt64);
    int32_t* llp = ll.data_ptr<int32_t>();
    int64_t* gbp = gb.data_ptr<int64_t>();
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t g = 0; g < ng; ++g) {
        int64_t tot = 0;
        for (int64_t j = 0; j < L; ++j) {
            int64_t b = 0;
            for (int64_t s = 0; s < S; ++s) {
                int64_t i = g * G + s * L + j;
                if (i >= N) break;
                b += lp[(xp[i] >> 7) & 0xFF];
            }
            llp[g * L + j] = (int32_t)b;
            tot += b;
        }
        gbp[g] = (tot + 31) / 32 * 32;
    }
    return {ll, gb};
}

// Pass 2: write the bit streams (words must be zeroed, size >= goff[ng]/32 + 2) and the sign+mantissa bytes.
void enc_write(torch::Tensor x, torch::Tensor codes, torch::Tensor lens, int64_t L, int64_t S, torch::Tensor goff,
               torch::Tensor words, torch::Tensor sm, int64_t threads) {
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.data_ptr<int16_t>());
    const int32_t* cp = codes.data_ptr<int32_t>();
    const uint8_t* lp = lens.data_ptr<uint8_t>();
    const int64_t* gp = goff.data_ptr<int64_t>();
    uint32_t* wp = reinterpret_cast<uint32_t*>(words.data_ptr<int32_t>());
    uint8_t* sp = sm.data_ptr<uint8_t>();
    int64_t N = x.numel(), G = L * S, ng = n_groups(N, G);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t g = 0; g < ng; ++g) {
        uint32_t* w = wp + gp[g] / 32;
        uint64_t acc = 0;
        int nb = 0;
        for (int64_t j = 0; j < L; ++j) {
            for (int64_t s = 0; s < S; ++s) {
                int64_t i = g * G + s * L + j;
                if (i >= N) break;
                uint16_t v = xp[i];
                int e = (v >> 7) & 0xFF;
                int l = lp[e];
                acc = (acc << l) | (uint64_t)(uint32_t)cp[e];
                nb += l;
                if (nb >= 32) {
                    *w++ = (uint32_t)(acc >> (nb - 32));
                    nb -= 32;
                }
            }
        }
        if (nb > 0) *w++ = (uint32_t)(acc << (32 - nb));
        int64_t i1 = std::min(N, (g + 1) * G);
        for (int64_t i = g * G; i < i1; ++i) {
            uint16_t v = xp[i];
            sp[i] = (uint8_t)(((v >> 8) & 0x80) | (v & 0x7F));
        }
    }
}

// CPU reference decoder (same algorithm as the GPU kernel). lut [2^LMAX] int16 = sym | len << 8.
void decode(torch::Tensor words, torch::Tensor lane_len, torch::Tensor goff, torch::Tensor lut, torch::Tensor sm,
            int64_t L, int64_t S, int64_t LMAX, torch::Tensor out, int64_t threads) {
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(words.data_ptr<int32_t>());
    const uint16_t* llp = reinterpret_cast<const uint16_t*>(lane_len.data_ptr<int16_t>());
    const int64_t* gp = goff.data_ptr<int64_t>();
    const uint16_t* lp = reinterpret_cast<const uint16_t*>(lut.data_ptr<int16_t>());
    const uint8_t* sp = sm.data_ptr<uint8_t>();
    uint16_t* op = reinterpret_cast<uint16_t*>(out.data_ptr<int16_t>());
    int64_t N = out.numel(), G = L * S, ng = n_groups(N, G);
    const uint64_t mask = (1ull << LMAX) - 1;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t g = 0; g < ng; ++g) {
        int64_t pos = gp[g];
        for (int64_t j = 0; j < L; ++j) {
            int64_t p = pos;
            for (int64_t s = 0; s < S; ++s) {
                int64_t i = g * G + s * L + j;
                if (i >= N) break;
                int64_t wi = p >> 5;
                int o = (int)(p & 31);
                uint64_t win = ((uint64_t)wp[wi] << 32) | wp[wi + 1];
                uint16_t e = lp[(win >> (64 - LMAX - o)) & mask];
                p += e >> 8;
                uint8_t m = sp[i];
                op[i] = (uint16_t)(((m & 0x80) << 8) | ((e & 0xFF) << 7) | (m & 0x7F));
            }
            pos += llp[g * L + j];
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("enc_sizes", &enc_sizes);
    m.def("enc_write", &enc_write);
    m.def("decode", &decode);
}
