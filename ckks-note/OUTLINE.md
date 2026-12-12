# CKKS for Computer Architects

The [tutorial](main.pdf) follows a small encrypted dot product from complex slots to modular arithmetic and GPU kernels. The toy parameters and deterministic randomness are for teaching only.

## Run the examples

- `make toy` regenerates the LaTeX tables, macros, JSON and C++ fixtures in `gen/`. Use Python 3.9 or newer. The examples use only the standard library.
- `make test` regenerates the examples, runs the Python arithmetic checks and tests the CUDA listings sequentially on a CPU with a C++17 compiler supporting 128-bit integers. This checks indexing and arithmetic. GPU execution and performance need separate tests.
- `make` builds `main.pdf` with TeX Live, latexmk and minted. The [Makefile](Makefile) keeps intermediates in `tmp/`.

Start with [run_example](code/toy_ckks.py) to see the computation. [ckks.py](code/ckks.py) implements the arithmetic and [export_toy.py](code/export_toy.py) formats the results. Edit the generators to change a table. The [Python tests](code/test_ckks.py) and [C++ tests](code/test_kernels.cpp) check the same conventions.

## Running example

| Parameter | Toy example | Larger configurations in the notes |
| --- | --- | --- |
| Ring degree and capacity | 8, 4 complex slots | 65,536, 32,768 complex slots |
| Chain | 65,537 × 1,153 × 977 × 1,009 | 48 or 51 limbs in the benchmark examples |
| Special primes | 8,737 and 8,753 | 12 or 13 primes |
| Initial scale | 1,024 | Depends on the preset |
| Top-level digits | Two groups of two primes | Four groups of up to 12 or 13 primes |

For inputs (1, 2, 3, 4) and (5, 6, 7, 8), the sum targets (6, 8, 10, 12). The product targets (5, 12, 21, 32).

| Step | Level | Ideal output |
| --- | --- | --- |
| Encrypt both vectors | 3 | The two inputs |
| Tensor product, relinearization, rescale | 2 | (5, 12, 21, 32) |
| Rotate and add by two, then by one | 2 | 70 in every slot |
| Multiply by 1/4 and rescale | 1 | 17.5 |
| Multiply by 1/32 and rescale | 0 | 0.546875 |

ModRaise lifts both ciphertext components. The script then decrypts to illustrate CoeffToSlot, EvalMod and SlotToCoeff in the clear. It keeps fractional coefficient errors visible. This model does not produce a refreshed ciphertext.

## Reading guide

| Section | Question | Source |
| --- | --- | --- |
| 1–2 | What does FHE compute and what does it cost? | [Introduction](tex/intro.tex) |
| 3 | Which ring and roots do we use? | [Mathematics](tex/math.tex) |
| 4 | What does the secret cancel in LWE and Ring-LWE? | [Lattices](tex/lattice.tex), [LWE examples](code/toy_lwe.py) |
| 5 | Which integer does fast BConv carry to a new prime? | [CRT and RNS](tex/crt.tex), [CRT examples](code/toy_crt.py) |
| 6 | Why do odd roots give the correct wraparound sign? | [NTT](tex/ntt.tex), [CUDA listings](code/kernels/) |
| 7 | How do complex slots, coefficients and NTT rows differ? | [CKKS setup](tex/ckks-setup.tex) |
| 8 | Why do products and rotations need key switching? | [Operations](tex/ckks-ops.tex) |
| 9 | Why does lifting the modulus leave multiples of the old modulus? | [Bootstrapping](tex/bootstrap.tex) |
| 10 | Which operations move data across limbs or devices? | [GPU costs](tex/gpu.tex) |
| A–C | How can I reproduce the values and read the Cheddar sketch? | [Examples and CPU tests](tex/appendix.tex) |
| D | When does LWE rounding fail, and how does CKKS slot error grow? | [Noise analysis](tex/noise.tex), [LWE margins](gen/tab-lwe-noise.tex), [CKKS errors](gen/tab-noise.tex) |

## Figures and code listings

The chapters include editable TikZ files from [fig/](fig/). The rescaling plot and rotate-and-add figure read the same generated values as the appendices. CUDA listings include the tested kernel files directly. The shared minted style and source headers are in [main.tex](main.tex).

## Editorial conventions

Keep the architecture perspective and use the notation in [macro.tex](macro.tex). Prefer published references, value-free definitions, and numbered examples with indented text and unboxed architecture notes. Distinguish the 48-limb Cheddar benchmark from the 47-limb top level of its `bootparam_40` preset. In the toy model one rescale drops one prime. Real presets can change several limbs per level.
