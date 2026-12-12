// Runs the CUDA snippets of the notes on the CPU against the toy example
// produced by code/toy_ckks.py (gen/toy_data.h).  Build:  make test
#include <cstdio>
#include <iterator>
#include <vector>
#include "cuda_shim.h"
#include "kernels/modarith.cuh"
#include "kernels/elementwise.cuh"
#include "kernels/tensor.cuh"
#include "kernels/ntt.cuh"
#include "kernels/intt.cuh"
#include "kernels/bconv.cuh"
#include "kernels/automorphism.cuh"
#include "kernels/keymult.cuh"
#include "kernels/rescale.cuh"
#include "../gen/toy_data.h"

using u32 = uint32_t;
using u64 = uint64_t;
static const int N = TOY_N;
static int fails = 0;

static u64 mu_of(u32 q) { return (u64)(((unsigned __int128)1 << 64) / q); }
static u32 inv_mod(u32 a, u32 q) {  // q prime
  u64 r = 1, b = a % q, e = q - 2;
  while (e) {
    if (e & 1) r = r * b % q;
    b = b * b % q;
    e >>= 1;
  }
  return (u32)r;
}
static void check(const char* what, const u32* got, const u32* want, int n) {
  for (int i = 0; i < n; ++i) {
    if (got[i] != want[i]) {
      std::printf("%s: word %d, got %u, expected %u\n", what, i, got[i], want[i]);
      ++fails;
      return;
    }
  }
  std::printf("%-46s ok\n", what);
}

int main() {
  constexpr int L = std::size(CHAIN);
  std::vector<u32> q(CHAIN, CHAIN + L);
  std::vector<u64> mu(L);
  for (int l = 0; l < L; ++l) mu[l] = mu_of(q[l]);
  dim3 grid((N + 255) / 256, L), block(256);

  // 1. element-wise product vs. plain % arithmetic
  std::vector<u32> c(L * N), want(L * N);
  LAUNCH(mul_mod_kernel, grid, block, P1_RNS, P2_RNS, c.data(), q.data(), mu.data(), N);
  for (int l = 0; l < L; ++l)
    for (int k = 0; k < N; ++k)
      want[l * N + k] = (u32)((u64)P1_RNS[l * N + k] * P2_RNS[l * N + k] % q[l]);
  check("mul_mod_kernel (Barrett) vs. %", c.data(), want.data(), L * N);

  // Exercise the high bits that the small tutorial primes never reach.
  {
    constexpr u32 prime = (1u << 31) - 1;
    const u64 inputs[] = {0, prime - 1, prime, (u64)prime * prime, UINT64_MAX};
    u32 got[std::size(inputs)], expected[std::size(inputs)];
    for (size_t i = 0; i < std::size(inputs); ++i) {
      got[i] = barrett64(inputs[i], prime, mu_of(prime));
      expected[i] = inputs[i] % prime;
    }
    check("barrett64 full-width inputs", got, expected, std::size(inputs));
  }

  // 2. Use four distinct word arrays so swapping d0 and d2 would be detected.
  std::vector<u32> d0(L * N), d1(L * N), d2(L * N), w0(L * N), w1(L * N), w2(L * N);
  LAUNCH(tensor_kernel, grid, block, P1_RNS, P2_RNS, P1_NTT_NAT, P1_AUTO5_NTT_NAT,
         d0.data(), d1.data(), d2.data(), q.data(), mu.data(), N);
  for (int l = 0; l < L; ++l)
    for (int k = 0; k < N; ++k) {
      int i = l * N + k;
      u64 a0 = P1_RNS[i], a1 = P2_RNS[i];
      u64 b0 = P1_NTT_NAT[i], b1 = P1_AUTO5_NTT_NAT[i];
      w0[i] = (u32)(a0 * b0 % q[l]);
      w1[i] = (u32)((a0 * b1 + a1 * b0) % q[l]);
      w2[i] = (u32)(a1 * b1 % q[l]);
    }
  check("tensor_kernel d0", d0.data(), w0.data(), L * N);
  check("tensor_kernel d1", d1.data(), w1.data(), L * N);
  check("tensor_kernel d2", d2.data(), w2.data(), L * N);

  // 3. forward NTT (CT, bit-reversed out) vs. Python
  std::vector<u32> x(P1_RNS, P1_RNS + L * N);
  ntt_forward(x.data(), PSI_REV, q.data(), mu.data(), N, L);
  check("ntt_forward(p1) vs. toy_ckks.py", x.data(), P1_NTT_BITREV, L * N);

  // 4. inverse NTT (GS) brings it back
  ntt_inverse(x.data(), PSI_INV_REV, N_INV, q.data(), mu.data(), N, L);
  check("ntt_inverse(ntt(p1)) == p1", x.data(), P1_RNS, L * N);

  // 5. automorphism X -> X^5 in the NTT domain (natural order)
  std::vector<u32> y(L * N);
  LAUNCH(automorphism_kernel, grid, block, P1_NTT_NAT, y.data(), N, 5);
  check("automorphism_kernel(g=5) vs. NTT(p1(X^5))", y.data(), P1_AUTO5_NTT_NAT, L * N);

  // 6. BConv: ModUp of digit {q2,q3} to {q0,q1,p0,p1}
  {
    constexpr int LS = std::size(MODUP_SRC_PRIMES);
    constexpr int KD = std::size(MODUP_DST_PRIMES);
    const u32* qs = MODUP_SRC_PRIMES;
    const u32* ps = MODUP_DST_PRIMES;
    u32 qhat_inv[LS], table[KD * LS];
    u64 mus[LS], mup[KD];
    u64 Qd = 1;
    for (int l = 0; l < LS; ++l) {
      mus[l] = mu_of(qs[l]);
      Qd *= qs[l];
    }
    for (int l = 0; l < LS; ++l) qhat_inv[l] = inv_mod((u32)((Qd / qs[l]) % qs[l]), qs[l]);
    for (int j = 0; j < KD; ++j) {
      mup[j] = mu_of(ps[j]);
      for (int l = 0; l < LS; ++l) table[j * LS + l] = (u32)((Qd / qs[l]) % ps[j]);
    }
    std::vector<u32> out(KD * N);
    LAUNCH((bconv_kernel<LS, KD>), dim3((N + 255) / 256), block, MODUP_SRC, out.data(),
           qs, mus, qhat_inv, ps, mup, table, N);
    check("bconv_kernel (ModUp digit 1) vs. toy_ckks.py", out.data(), MODUP_OUT, KD * N);
  }

  // 7. key_mult: dnum = 2 digits over 4 limbs vs. plain arithmetic
  {
    const int dn = 2;
    std::vector<u32> dt(dn * L * N), kb(dn * L * N), ka(dn * L * N);
    for (int i = 0; i < dn * L * N; ++i) {         // deterministic test words
      int l = (i / N) % L;
      dt[i] = (u32)((1234567u * (i + 1)) % q[l]);
      kb[i] = (u32)((7654321u * (i + 3)) % q[l]);
      ka[i] = (u32)((2468013u * (i + 5)) % q[l]);
    }
    std::vector<u32> a0(L * N), a1(L * N), e0(L * N), e1(L * N);
    LAUNCH(key_mult_kernel, grid, block, dt.data(), kb.data(), ka.data(), a0.data(), a1.data(),
           q.data(), mu.data(), N, L, dn);
    for (int i = 0; i < L * N; ++i) {
      int l = i / N;
      u64 s0 = 0, s1 = 0;
      for (int j = 0; j < dn; ++j) {
        s0 = (s0 + (u64)dt[j * L * N + i] * kb[j * L * N + i]) % q[l];
        s1 = (s1 + (u64)dt[j * L * N + i] * ka[j * L * N + i]) % q[l];
      }
      e0[i] = (u32)s0; e1[i] = (u32)s1;
    }
    check("key_mult_kernel acc0", a0.data(), e0.data(), L * N);
    check("key_mult_kernel acc1", a1.data(), e1.data(), L * N);
  }

  // 8. rescale c0 of the relinearised product: level 3 -> 2
  {
    const int Lo = L - 1;
    u32 q_last = q[L - 1];
    std::vector<u32> v(RESCALE_IN_C0_BITREV + (L - 1) * N, RESCALE_IN_C0_BITREV + L * N);
    u32 ql[1] = {q_last}; u64 mul[1] = {mu[L - 1]};
    ntt_inverse(v.data(), PSI_INV_REV + (L - 1) * N, N_INV + (L - 1), ql, mul, N, 1);
    std::vector<u32> r(Lo * N), out(Lo * N), qinv(Lo);
    LAUNCH(rescale_broadcast, dim3((N + 255) / 256, Lo), block, v.data(), r.data(),
           q.data(), mu.data(), q_last, N);
    ntt_forward(r.data(), PSI_REV, q.data(), mu.data(), N, Lo);
    for (int i = 0; i < Lo; ++i) qinv[i] = inv_mod(q_last % q[i], q[i]);
    LAUNCH(rescale_finish, dim3((N + 255) / 256, Lo), block, RESCALE_IN_C0_BITREV, r.data(),
           out.data(), q.data(), mu.data(), qinv.data(), N);
    check("rescale (INTT, broadcast, NTT, finish) c0", out.data(), RESCALE_OUT_C0_BITREV, Lo * N);
  }

  std::printf("%s\n", fails ? "SOME TESTS FAILED" : "all kernel tests passed");
  return fails ? 1 : 0;
}
