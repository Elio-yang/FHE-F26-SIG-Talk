// Automorphism X -> X^g on NTT-domain limbs stored in natural order
// (point k holds a(psi^{2k+1})): a pure gather, no arithmetic.
//   (a(X^g))(psi^{2k+1}) = a(psi^{g(2k+1)})  ->  source point (g(2k+1) mod 2N - 1)/2
__global__ void automorphism_kernel(const uint32_t* in, uint32_t* out, int N, int g) {
  int l = blockIdx.y;
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= N) return;
  int src = (int)(((uint64_t)g * (2 * k + 1) % (2 * N) - 1) / 2);
  out[(size_t)l * N + k] = in[(size_t)l * N + src];  // 4 B read, 4 B written
}
