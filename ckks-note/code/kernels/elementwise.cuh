// c = a * b (mod q_l) for every limb l and NTT point k.  Data layout: limb-major,
// word (l, k) at l * N + k.  Launch: grid((N + 255) / 256, num_limbs), block(256).
__global__ void mul_mod_kernel(const uint32_t* a, const uint32_t* b, uint32_t* c,
                               const uint32_t* q, const uint64_t* mu, int N) {
  int l = blockIdx.y;                              // limb = one prime q_l
  int k = blockIdx.x * blockDim.x + threadIdx.x;   // coefficient / NTT point
  if (k >= N) return;
  size_t idx = (size_t)l * N + k;
  c[idx] = mul_mod(a[idx], b[idx], q[l], mu[l]);   // 8 B in, 4 B out, ~6 instr.
}
