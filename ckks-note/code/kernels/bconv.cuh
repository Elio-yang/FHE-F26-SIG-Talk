// Fast basis conversion  {q_0..q_{r-1}} -> {p_0..p_{t-1}}  (coefficient form):
//   out[j][i] = sum_l (in[l][i] * qhat_inv[l] mod q_l) * table[j][l]   mod p_j
// with qhat_inv[l] = (Q/q_l)^{-1} mod q_l and table[j][l] = (Q/q_l) mod p_j.
// Assumes primes < 2^28 so up to 256 lazy products fit in 64 bits.
template <int R, int T>                            // r source and t target primes
__global__ void bconv_kernel(const uint32_t* in, uint32_t* out,
                             const uint32_t* q, const uint64_t* mu_q, const uint32_t* qhat_inv,
                             const uint32_t* p, const uint64_t* mu_p, const uint32_t* table,
                             int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;   // one coefficient (a column)
  if (i >= N) return;
  static_assert(R > 0 && R <= 256, "check the lazy accumulation bound");
  // Scale the source residues for coefficient i, then reuse them for every target.
  uint32_t col[R];
  for (int l = 0; l < R; ++l)
    col[l] = mul_mod(in[(size_t)l * N + i], qhat_inv[l], q[l], mu_q[l]);
  for (int j = 0; j < T; ++j) {                  // one table row per target prime
    uint64_t acc = 0;
    for (int l = 0; l < R; ++l)
      acc += (uint64_t)col[l] * table[j * R + l];  // lazy accumulation
    out[(size_t)j * N + i] = barrett64(acc, p[j], mu_p[j]);   // reduce once
  }
}
