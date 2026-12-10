// Fused tensor product of two ciphertexts (NTT form):
//   d0 = a0*b0,  d1 = a0*b1 + a1*b0,  d2 = a1*b1   (mod q_l)
// One pass: 4 words read, 3 written per (l, k), instead of 5 separate kernels
// (4 products + 1 add) that would read 10 and write 5 words.
__global__ void tensor_kernel(const uint32_t* a0, const uint32_t* a1,
                              const uint32_t* b0, const uint32_t* b1,
                              uint32_t* d0, uint32_t* d1, uint32_t* d2,
                              const uint32_t* q, const uint64_t* mu, int N) {
  int l = blockIdx.y;
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= N) return;
  size_t i = (size_t)l * N + k;
  uint32_t x0 = a0[i], x1 = a1[i], y0 = b0[i], y1 = b1[i];
  d0[i] = mul_mod(x0, y0, q[l], mu[l]);
  d1[i] = barrett64((uint64_t)x0 * y1 + (uint64_t)x1 * y0, q[l], mu[l]); // lazy add
  d2[i] = mul_mod(x1, y1, q[l], mu[l]);
}
