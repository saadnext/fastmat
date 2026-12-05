# fastmat

A lightweight, **fast** C11 dense matrix library built from scratch to explore hardware-aware optimization, CPU cache locality, and clean systems programming.

Rather than relying on complex assembly micro-kernels, `fastmat` achieves **~40+ GFLOPS** in pure portable C11 by combining 64-byte cache-line alignment, `restrict`-qualified SIMD auto-vectorization, `64×64` L1 cache tiling, and OpenMP multi-threading behind a simple, dependency-free API.

## Why I Built This

I built `fastmat` for fun and out of pure curiosity about how modern CPUs execute linear algebra under the hood—exploring how far portable C11 can go from a naive $O(N^3)$ triple loop (`~0.5 GFLOPS`) to cache-blocked, multi-threaded execution (`~42 GFLOPS`) without external dependencies.

## Features

- **Zero External Dependencies:** Pure C11 + `<math.h>` (optional OpenMP support via `-fopenmp`).
- **Smart Multiplication Dispatch (`fmat_mul`):** Automatically selects `i-k-j` loop ordering, `64×64` L1 cache tiling, or OpenMP multi-threading based on matrix dimensions.
- **Flexible Precision:** Defaults to `double`, configurable at compile time via `-DFAST_MAT_TYPE=float`.
- **Zero-Copy Views:** Wrap existing stack or heap buffers without allocating memory via `fmat_view`.
- **Explicit Error Diagnostics:** Clear `fmat_err` return codes (`FMAT_OK`, `FMAT_ERR_NULL`, `FMAT_ERR_DIM`, `FMAT_ERR_ALIAS`) and debug-only bounds assertions (`-DNDEBUG` compiles accessors down to raw pointer arithmetic).

## Benchmarks

Double-precision (`double`) square matrix multiplication ($C = A \times B$, $2N^3$ FLOPs) compiled with `gcc -std=c11 -O3 -march=native -DNDEBUG -fopenmp`:

| Matrix Size ($N$) | Naive (`i-j-k`) | Cache-Friendly (`i-k-j`) | L1 Tiled (`64×64`) | OpenMP Tiled | `fmat_mul` (Auto) |
| :---------------- | :-------------: | :----------------------: | :----------------: | :----------: | :---------------: |
| **256 × 256**     |   2.22 GFLOPS   |       15.53 GFLOPS       |    13.26 GFLOPS    | 21.47 GFLOPS | **28.20 GFLOPS**  |
| **1024 × 1024**   |   0.53 GFLOPS   |       7.00 GFLOPS        |    11.23 GFLOPS    | 30.74 GFLOPS | **41.87 GFLOPS**  |
| **2048 × 2048**   |        —        |       4.56 GFLOPS        |    10.30 GFLOPS    | 39.33 GFLOPS | **38.04 GFLOPS**  |

## Quick Start

Copy `fastmat.h` and `fastmat.c` into your project and include `fastmat.h`:

```c
#include "fastmat.h"
#include <stdio.h>

int main(void) {
    Fmat a = fmat_create(2, 3);
    Fmat b = fmat_create(3, 2);
    Fmat c = fmat_create(2, 2);

    fmat_set(a, 0, 0, 1.0); fmat_set(a, 0, 1, 2.0); fmat_set(a, 0, 2, 3.0);
    fmat_set(a, 1, 0, 4.0); fmat_set(a, 1, 1, 5.0); fmat_set(a, 1, 2, 6.0);

    fmat_set(b, 0, 0, 7.0);  fmat_set(b, 0, 1, 8.0);
    fmat_set(b, 1, 0, 9.0);  fmat_set(b, 1, 1, 10.0);
    fmat_set(b, 2, 0, 11.0); fmat_set(b, 2, 1, 12.0);

    if (fmat_mul(a, b, &c) == FMAT_OK) {
        printf("C = %.1f\n", fmat_get(c, 0, 0)); // 58.0
    }

    fmat_free(&a);
    fmat_free(&b);
    fmat_free(&c);
    return 0;
}
```

Compile directly with:

```bash
gcc -std=c11 -O3 -march=native -DNDEBUG -fopenmp main.c fastmat.c -o app -lm
```

_(Omit `-fopenmp` if single-threaded execution is preferred; `fastmat` falls back to single-threaded cache-tiled multiplication automatically.)_

## Building

`fastmat` includes a `Makefile` for Linux and macOS:

```bash
# Build the static library (libfastmat.a) tuned for your CPU
make lib

# Run unit tests with AddressSanitizer & UndefinedBehaviorSanitizer
make test

# Run GFLOPS performance benchmarks
make bench

# Remove build artifacts
make clean
```

### Linking Against `libfastmat.a`

After running `make lib`, link your project with:

```bash
gcc -std=c11 -O3 -fopenmp main.c -L. -lfastmat -o app -lm
```

To build and link single-precision (`float`) instead of the default `double`:

```bash
make clean && make TYPE=float lib
gcc -std=c11 -O3 -fopenmp -DFAST_MAT_TYPE=float main.c -L. -lfastmat -o app -lm
```

### Platform Notes

- **macOS (Apple Clang):** Apple's default compiler does not include OpenMP out of the box. Build single-threaded without OpenMP by overriding `OMP`:
  ```bash
  make OMP="" test
  make OMP="" lib
  ```
- **CPU Tuning (`-march=native`):** `make lib` and `make bench` compile with `-march=native` to unlock your CPU's SIMD instructions (AVX2/NEON). Avoid copying a compiled `libfastmat.a` binary to a machine with a different CPU architecture.
- **Windows:** `fastmat.c` uses C11 `aligned_alloc`; on MSVC, replace `aligned_alloc`/`free` with `_aligned_malloc`/`_aligned_free`.

## API Reference

### Lifecycle & Views

- `Fmat fmat_create(size_t rows, size_t cols)` — Allocates a 64-byte aligned, zero-initialized matrix.
- `Fmat fmat_eye(size_t n)` — Allocates an $n \times n$ identity matrix.
- `Fmat fmat_view(fmat_type *data, size_t rows, size_t cols)` — Wraps an existing buffer without allocating (do not call `fmat_free` on views).
- `void fmat_free(Fmat *m)` — Frees allocated memory and zeroes out the struct.

### Element Access

- `fmat_type fmat_get(Fmat m, size_t r, size_t c)` — Reads element `(r, c)`.
- `void fmat_set(Fmat m, size_t r, size_t c, fmat_type v)` — Writes `v` to element `(r, c)`.

### Operations

- `fmat_err fmat_mul(Fmat a, Fmat b, Fmat *c)` — Computes $C = A \times B$ (`c` must not alias `a` or `b`).
- `fmat_err fmat_add(Fmat a, Fmat b, Fmat *c)` — Computes $C = A + B$ (in-place safe).
- `fmat_err fmat_sub(Fmat a, Fmat b, Fmat *c)` — Computes $C = A - B$ (in-place safe).
- `fmat_err fmat_scale(Fmat a, fmat_type scalar, Fmat *c)` — Computes $C = s \cdot A$ (in-place safe).
- `fmat_err fmat_transpose(Fmat a, Fmat *c)` — Computes cache-tiled $C = A^T$ (`c` must not alias `a`).
