// One radix-2 Cooley-Tukey stage of the negacyclic NTT, on every limb.
// psi_rev[l][i] = psi_l^{bitrev(i)}; the output ends up in bit-reversed order.
__global__ void ntt_ct_stage(uint32_t* x, const uint32_t* psi_rev, const uint32_t* q,
                             const uint64_t* mu, int N, int m, int t) {
  int l = blockIdx.y;                              // limb
  int k = blockIdx.x * blockDim.x + threadIdx.x;   // butterfly 0 .. N/2-1
  if (k >= N / 2) return;
  int g = k / t;                                   // group: shares one twiddle
  int j = 2 * g * t + k % t;                       // butterfly pair (j, j + t)
  uint32_t* xl = x + (size_t)l * N;
  uint32_t w = psi_rev[(size_t)l * N + m + g];
  uint32_t u = xl[j];
  uint32_t v = mul_mod(xl[j + t], w, q[l], mu[l]);
  xl[j]     = add_mod(u, v, q[l]);                 // (u, v) -> (u + w v, u - w v)
  xl[j + t] = sub_mod(u, v, q[l]);
}
// Host side: log2(N) launches, each one a full pass over all limbs.
void ntt_forward(uint32_t* x, const uint32_t* psi_rev, const uint32_t* q,
                 const uint64_t* mu, int N, int num_limbs) {
  for (int m = 1, t = N / 2; m < N; m *= 2, t /= 2)
    LAUNCH(ntt_ct_stage, dim3((N / 2 + 255) / 256, num_limbs), dim3(256),
           x, psi_rev, q, mu, N, m, t);
}
