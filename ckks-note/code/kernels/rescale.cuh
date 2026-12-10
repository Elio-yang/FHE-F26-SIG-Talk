// Rescale by the last prime q_last (RNS, NTT form), in three steps:
//   (1) INTT of the last limb only        -> v (coefficients in [0, q_last))
//   (2) rescale_broadcast: r_i = [v]_centered mod q_i, then NTT of r under each q_i
//   (3) rescale_finish:    c'_i = (c_i - r_i) * q_last^{-1}  mod q_i
__global__ void rescale_broadcast(const uint32_t* v, uint32_t* r, const uint32_t* q,
                                  const uint64_t* mu, uint32_t q_last, int N) {
  int i = blockIdx.y, k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= N) return;
  uint32_t x = barrett64(v[k], q[i], mu[i]);       // v mod q_i
  if (v[k] > q_last / 2)                           // centered value is v - q_last
    x = sub_mod(x, barrett64(q_last, q[i], mu[i]), q[i]);
  r[(size_t)i * N + k] = x;
}
__global__ void rescale_finish(const uint32_t* c, const uint32_t* r_ntt, uint32_t* out,
                               const uint32_t* q, const uint64_t* mu,
                               const uint32_t* q_last_inv, int N) {
  int i = blockIdx.y, k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= N) return;
  size_t idx = (size_t)i * N + k;
  out[idx] = mul_mod(sub_mod(c[idx], r_ntt[idx], q[i]), q_last_inv[i], q[i], mu[i]);
}
