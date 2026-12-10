// KeyMult (inner product with the key-switching key), NTT form, all
// limbs of P*Q_l.  dtil[j] is the j-th ModUp'ed digit; the key has one
// (b_j, a_j) pair per digit:   acc0 = sum_j dtil_j * b_j,  acc1 = sum_j dtil_j * a_j.
// Lazy 64-bit accumulation: each product is < 2^62 for primes < 2^31, so up
// to 4 digits fit in 64 bits; a larger dnum needs an intermediate reduction.
__global__ void key_mult_kernel(const uint32_t* dtil, const uint32_t* evk_b,
                                const uint32_t* evk_a, uint32_t* acc0, uint32_t* acc1,
                                const uint32_t* q, const uint64_t* mu,
                                int N, int num_limbs, int dnum) {
  int l = blockIdx.y;
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= N) return;
  size_t idx = (size_t)l * N + k, stride = (size_t)num_limbs * N;
  uint64_t s0 = 0, s1 = 0;
  for (int j = 0; j < dnum; ++j) {                 // key words are used once:
    uint64_t d = dtil[j * stride + idx];           // 3*dnum words read per
    s0 += d * evk_b[j * stride + idx];             // 2 words written
    s1 += d * evk_a[j * stride + idx];
  }
  acc0[idx] = barrett64(s0, q[l], mu[l]);
  acc1[idx] = barrett64(s1, q[l], mu[l]);
}
