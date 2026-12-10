// One Gentleman-Sande stage of the inverse negacyclic NTT (bit-reversed in,
// natural out). psi_inv_rev[l][i] = psi_l^{-bitrev(i)}.
__global__ void intt_gs_stage(uint32_t* x, const uint32_t* psi_inv_rev, const uint32_t* q,
                              const uint64_t* mu, int N, int h, int t) {
  int l = blockIdx.y;
  int k = blockIdx.x * blockDim.x + threadIdx.x;   // butterfly 0 .. N/2-1
  if (k >= N / 2) return;
  int g = k / t;
  int j = 2 * g * t + k % t;
  uint32_t* xl = x + (size_t)l * N;
  uint32_t w = psi_inv_rev[(size_t)l * N + h + g];
  uint32_t u = xl[j], v = xl[j + t];
  xl[j]     = add_mod(u, v, q[l]);                 // (u, v) -> (u + v, (u - v) w)
  xl[j + t] = mul_mod(sub_mod(u, v, q[l]), w, q[l], mu[l]);
}
__global__ void scale_kernel(uint32_t* x, const uint32_t* c, const uint32_t* q,
                             const uint64_t* mu, int N) {   // x_l *= c_l
  int l = blockIdx.y, k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < N) x[(size_t)l * N + k] = mul_mod(x[(size_t)l * N + k], c[l], q[l], mu[l]);
}
void ntt_inverse(uint32_t* x, const uint32_t* psi_inv_rev, const uint32_t* n_inv,
                 const uint32_t* q, const uint64_t* mu, int N, int num_limbs) {
  for (int h = N / 2, t = 1; h >= 1; h /= 2, t *= 2)
    LAUNCH(intt_gs_stage, dim3((N / 2 + 255) / 256, num_limbs), dim3(256),
           x, psi_inv_rev, q, mu, N, h, t);
  LAUNCH(scale_kernel, dim3((N + 255) / 256, num_limbs), dim3(256), x, n_inv, q, mu, N);
}
