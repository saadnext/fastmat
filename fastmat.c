#include "fastmat.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline fmat_err validate_mul(Fmat a, Fmat b, const Fmat *c) {
    if (!a.data || !b.data || !c || !c->data)
        return FMAT_ERR_NULL;
    if (a.cols != b.rows || c->rows != a.rows || c->cols != b.cols) {
        return FMAT_ERR_DIM;
    }
    if (c->data == a.data || c->data == b.data)
        return FMAT_ERR_ALIAS;
    return FMAT_OK;
}

static inline size_t min_zu(size_t a, size_t b) { return (a < b) ? a : b; }

Fmat fmat_create(size_t rows, size_t cols) {
    if (rows == 0 || cols == 0) {
        return (Fmat){0};
    }
    Fmat m;
    if (rows > SIZE_MAX / sizeof(*m.data) / cols) {
        return (Fmat){0};
    }
    size_t total_bytes = rows * cols * sizeof(*m.data);
    total_bytes = (total_bytes + 63) & ~((size_t)63);
    m.data = aligned_alloc(64, total_bytes);
    if (!m.data) {
        return (Fmat){0};
    }
    memset(m.data, 0, total_bytes);
    m.rows = rows;
    m.cols = cols;
    return m;
}

void fmat_free(Fmat *m) {
    if (!m)
        return;
    free(m->data);
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

#ifdef FASTMAT_BENCH
#define FMAT_INTERNAL
#else
#define FMAT_INTERNAL static
#endif

#ifdef FASTMAT_BENCH
fmat_err fmat_mul_naive(Fmat a, Fmat b, Fmat *c) {
    fmat_err validation_state = validate_mul(a, b, c);
    if (validation_state != FMAT_OK)
        return validation_state;
    for (size_t i = 0; i < a.rows; ++i) {
        size_t offset_a = i * a.cols;
        for (size_t j = 0; j < b.cols; ++j) {
            fmat_type s = 0;
            for (size_t k = 0; k < a.cols; ++k) {
                s += a.data[offset_a + k] * b.data[k * b.cols + j];
            }
            c->data[i * c->cols + j] = s;
        }
    }
    return FMAT_OK;
}
#endif

FMAT_INTERNAL fmat_err fmat_mul_ikj(Fmat a, Fmat b, Fmat *c) {
    fmat_err validation_state = validate_mul(a, b, c);
    if (validation_state != FMAT_OK)
        return validation_state;
    memset(c->data, 0, c->rows * c->cols * sizeof(*c->data));
    const fmat_type *restrict pa = a.data;
    const fmat_type *restrict pb = b.data;
    fmat_type *restrict pc = c->data;
    for (size_t i = 0; i < a.rows; ++i) {
        size_t offset_a = i * a.cols;
        size_t offset_c = i * c->cols;
        for (size_t k = 0; k < a.cols; ++k) {
            size_t offset_b = k * b.cols;
            fmat_type r = pa[offset_a + k];
            for (size_t j = 0; j < b.cols; ++j) {
                pc[offset_c + j] += r * pb[offset_b + j];
            }
        }
    }
    return FMAT_OK;
}

FMAT_INTERNAL fmat_err fmat_mul_tiled(Fmat a, Fmat b, Fmat *c) {
    fmat_err validation_state = validate_mul(a, b, c);
    if (validation_state != FMAT_OK)
        return validation_state;
    memset(c->data, 0, c->rows * c->cols * sizeof(*c->data));
    const fmat_type *restrict pa = a.data;
    const fmat_type *restrict pb = b.data;
    fmat_type *restrict pc = c->data;
    size_t BLOCK = 64;
    for (size_t ii = 0; ii < a.rows; ii += BLOCK) {
        size_t i_end = min_zu(ii + BLOCK, a.rows);
        for (size_t kk = 0; kk < a.cols; kk += BLOCK) {
            size_t k_end = min_zu(kk + BLOCK, a.cols);
            for (size_t jj = 0; jj < b.cols; jj += BLOCK) {
                size_t j_end = min_zu(jj + BLOCK, b.cols);
                for (size_t i = ii; i < i_end; ++i) {
                    size_t offset_a = i * a.cols;
                    size_t offset_c = i * c->cols;
                    for (size_t k = kk; k < k_end; ++k) {
                        size_t offset_b = k * b.cols;
                        fmat_type r = pa[offset_a + k];

                        for (size_t j = jj; j < j_end; ++j) {
                            pc[offset_c + j] += r * pb[offset_b + j];
                        }
                    }
                }
            }
        }
    }
    return FMAT_OK;
}

FMAT_INTERNAL fmat_err fmat_mul_omp(Fmat a, Fmat b, Fmat *c) {
    fmat_err validation_state = validate_mul(a, b, c);
    if (validation_state != FMAT_OK)
        return validation_state;
    memset(c->data, 0, c->rows * c->cols * sizeof(*c->data));
    const fmat_type *restrict pa = a.data;
    const fmat_type *restrict pb = b.data;
    fmat_type *restrict pc = c->data;
    size_t BLOCK = 64;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif /* _OPENMP */
    for (size_t ii = 0; ii < a.rows; ii += BLOCK) {
        size_t i_end = min_zu(ii + BLOCK, a.rows);
        for (size_t kk = 0; kk < a.cols; kk += BLOCK) {
            size_t k_end = min_zu(kk + BLOCK, a.cols);
            for (size_t jj = 0; jj < b.cols; jj += BLOCK) {
                size_t j_end = min_zu(jj + BLOCK, b.cols);
                for (size_t i = ii; i < i_end; ++i) {
                    size_t offset_a = i * a.cols;
                    size_t offset_c = i * c->cols;
                    for (size_t k = kk; k < k_end; ++k) {
                        size_t offset_b = k * b.cols;
                        fmat_type r = pa[offset_a + k];

                        for (size_t j = jj; j < j_end; ++j) {
                            pc[offset_c + j] += r * pb[offset_b + j];
                        }
                    }
                }
            }
        }
    }
    return FMAT_OK;
}

fmat_err fmat_mul(Fmat a, Fmat b, Fmat *c) {
    fmat_err validation_state = validate_mul(a, b, c);
    if (validation_state != FMAT_OK)
        return validation_state;
    uint64_t ops = (uint64_t)a.rows * a.cols;
    if (ops < 256 * 256 * 256) {
        ops *= b.cols;
    }
    if (ops <= 32 * 32 * 32)
        return fmat_mul_ikj(a, b, c);
    else if (ops < 256 * 256 * 256)
        return fmat_mul_tiled(a, b, c);
    return fmat_mul_omp(a, b, c);
}

Fmat fmat_eye(size_t n) {
    Fmat m = fmat_create(n, n);
    if (!m.data)
        return m;
    for (size_t i = 0; i < n; ++i) {
        m.data[i * n + i] = (fmat_type)1;
    }
    return m;
}

fmat_err fmat_add(Fmat a, Fmat b, Fmat *c) {
    if (!a.data || !b.data || !c || !c->data)
        return FMAT_ERR_NULL;
    if (a.rows != b.rows || a.cols != b.cols || a.rows != c->rows || a.cols != c->cols)
        return FMAT_ERR_DIM;
    size_t n = a.rows * a.cols;
    for (size_t i = 0; i < n; ++i) {
        c->data[i] = a.data[i] + b.data[i];
    }
    return FMAT_OK;
}

fmat_err fmat_sub(Fmat a, Fmat b, Fmat *c) {
    if (!a.data || !b.data || !c || !c->data)
        return FMAT_ERR_NULL;
    if (a.rows != b.rows || a.cols != b.cols || a.rows != c->rows || a.cols != c->cols)
        return FMAT_ERR_DIM;
    size_t n = a.rows * a.cols;
    for (size_t i = 0; i < n; ++i) {
        c->data[i] = a.data[i] - b.data[i];
    }
    return FMAT_OK;
}

fmat_err fmat_scale(Fmat a, fmat_type scalar, Fmat *c) {
    if (!a.data || !c || !c->data)
        return FMAT_ERR_NULL;
    if (a.rows != c->rows || a.cols != c->cols)
        return FMAT_ERR_DIM;
    size_t n = a.rows * a.cols;
    for (size_t i = 0; i < n; ++i) {
        c->data[i] = scalar * a.data[i];
    }
    return FMAT_OK;
}

fmat_err fmat_transpose(Fmat a, Fmat *c) {
    if (!a.data || !c || !c->data)
        return FMAT_ERR_NULL;
    if (a.rows != c->cols || a.cols != c->rows)
        return FMAT_ERR_DIM;
    if (a.data == c->data)
        return FMAT_ERR_ALIAS;
    const fmat_type *restrict pa = a.data;
    fmat_type *restrict pc = c->data;
    size_t BLOCK = 64;
    for (size_t ii = 0; ii < a.rows; ii += BLOCK) {
        size_t i_end = min_zu(ii + BLOCK, a.rows);
        for (size_t jj = 0; jj < a.cols; jj += BLOCK) {
            size_t j_end = min_zu(jj + BLOCK, a.cols);
            for (size_t i = ii; i < i_end; ++i) {
                size_t offset_a = i * a.cols;
                for (size_t j = jj; j < j_end; ++j) {
                    pc[j * c->cols + i] = pa[offset_a + j];
                }
            }
        }
    }
    return FMAT_OK;
}
