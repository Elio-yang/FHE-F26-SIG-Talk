# CKKS for Computer Architects — outline

Tutorial notes that follow `fhe-gpu-yang.pptx` and the crypto notes (`crypto-notes/tex/{lwe,crt,ntt,ckks}.tex`),
with cost/bound data from the published papers (Cheddar, Theodosian, 100x, Cerium) and the cheddar-fhe source.
Style rules: only published references; no colour boxes (indented blocks); value-free definitions.
Notation follows `crypto-notes/macro.tex`.

## Running example (used in every chapter)

| item | toy value | real value (Cheddar / Cerium) |
| --- | --- | --- |
| ring degree N | 8 (4 complex slots) | 2^16 (32,768 slots) |
| messages | z1 = (1,2,3,4), z2 = (5,6,7,8) | up to 32,768 numbers |
| chain Q_3 | q0 · q1 · q2 · q3 (q0 ≈ 2^16, q1..q3 ≈ 2^10, all ≡ 1 mod 16) | 48–51 primes < 2^31 |
| special P | p0 · p1 (≈ 2^13 each) | 12–13 primes |
| scale Δ | 2^10 | 2^28–2^40 |
| dnum / α | 2 digits of 2 primes | dnum 4, α 12–13 |
| secret, noise | ternary s, small e | ternary s (HW 2^15 or sparse), e ~ D(σ≈3.2) |

Computation traced end-to-end: z1 + z2 = (6,8,10,12); z1 ⊙ z2 = (5,12,21,32) (HMult → relin → rescale, level 3 → 2);
⟨z1,z2⟩ = 70 via two rotate-and-adds (Rot by 2, Rot by 1); mean = 70 · 0.25 = 17.5 (PMult → rescale, level 2 → 1);
then bootstrapping: drop to level 0, ModRaise to Q_3 (shows m + q0·I), CoeffToSlot / EvalMod / SlotToCoeff simulated in the clear.
All numbers come from `code/toy_ckks.py`, which writes `gen/*.tex`.

## Structure

1. **Notation, conventions and parameters** — notation table, conventions (words, limbs, NTT order, op/B), toy vs. real parameters, the running example.
   **Why FHE, and why it is expensive** — in-use data; 100× data expansion; kernel chains; bootstrapping; latency table (RTX 4090: HAdd 48 µs, HMult 533 µs, HRot 476 µs, Rescale 68 µs, Boot 31.6 ms).
2. **Lattices, LWE and Ring-LWE**
   - modular arithmetic in hardware words; lattices, SVP/CVP; LWE (toy mod 17); Regev-style encryption; small secret / small noise
   - polynomial ring R_q, negacyclic convolution (toy N=4, q=17); RLWE as a negacyclic matrix; why rings.
3. **CRT and RNS**
   - CRT (formal), RNS limbs, L × N layout; reconstruction and why FHE avoids it
   - fast base conversion (BConv): formula, the u·Q slack, BConv as a small GEMM; running example primes.
4. **NTT**
   - roots of unity, q ≡ 1 (mod 2N); negacyclic NTT/INTT; butterflies (CT forward, GS inverse), bit reversal
   - double-CRT (coefficient vs evaluation representation); modular reduction (Barrett / Montgomery / Shoup)
   - CUDA: element-wise mul_mod, one NTT stage; memory passes and L2 bound; the four kernel types.
5. **CKKS setup: parameters, encoding, keys, encryption** (running example from here on)
   - parameter set, modulus chain, ciphertext tensor 2 × (ℓ+1) × N, sizes; *domain map* (slot / coeff / RNS-coeff / RNS-NTT)
   - encoding (canonical embedding, slot order by powers of 5, special FFT) — toy encode of z1, z2
   - KeyGen (sk, pk, rlk, Galois keys, hybrid key format with P and dnum); Enc / Dec in RNS-NTT form — toy limbs.
6. **Homomorphic operations**
   - CAdd / PAdd / PMult / constant mult — toy z1 + z2
   - CMult tensor (d0, d1, d2)
   - key switching (the core): gadget idea, hybrid KS = ModUp → KeyMult → ModDown, domain transitions, toy digits, cost (NTT count, key bytes, dnum trade-off), CUDA (BConv, KeyMult)
   - Relin; Rescale (RNS formula, INTT last limb, NTT for each other prime) — toy level 3 → 2, decode (5,12,21,32); CUDA
   - rotation: automorphism X → X^{5^k}, permutation in NTT domain, Galois key, rotate-and-sum → 70; hoisting; CUDA
   - level / scale management; PMult by 0.25 + rescale → 17.5; per-operation summary table (formula, kernels, #NTT, bytes, bound, latency).
7. **Bootstrapping** — ModRaise (toy m + q0·I), CoeffToSlot (homomorphic DFT, diagonals + BSGS), EvalMod (scaled sine, Chebyshev + double angle; toy in the clear), SlotToCoeff; level budget; cost breakdown (NTT 6.7 ms, BConv 3.0 ms, rest 20 ms, 53 GB moved).
8. **CKKS on GPUs** — roofline (all memory-bound), sizes of ciphertexts/keys/weights, optimizations (fusion, 32-bit words, on-the-fly twiddles, key reuse/hoisting, dnum), multi-GPU (limb partitioning, IBKS / OAKS), takeaways.
- **Appendix A**: full toy-example reference tables. **Appendix B**: how the CUDA snippets are tested on a CPU.
