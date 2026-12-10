// 32-bit modular arithmetic for one RNS prime q < 2^31.
// mu = floor(2^64 / q) is precomputed per prime (Barrett reduction).
__device__ __forceinline__ uint32_t barrett64(uint64_t x, uint32_t q, uint64_t mu) {
  uint64_t t = __umul64hi(x, mu);            // t = floor(x / q) or one less
  uint32_t r = (uint32_t)(x - t * q);        // r in [0, 2q)
  return r >= q ? r - q : r;                 // one conditional subtract
}
__device__ __forceinline__ uint32_t mul_mod(uint32_t a, uint32_t b, uint32_t q, uint64_t mu) {
  return barrett64((uint64_t)a * b, q, mu);  // 64-bit product, then reduce
}
__device__ __forceinline__ uint32_t add_mod(uint32_t a, uint32_t b, uint32_t q) {
  uint32_t s = a + b;                        // a, b < q < 2^31: no overflow
  return s >= q ? s - q : s;
}
__device__ __forceinline__ uint32_t sub_mod(uint32_t a, uint32_t b, uint32_t q) {
  return a >= b ? a - b : a + q - b;
}
