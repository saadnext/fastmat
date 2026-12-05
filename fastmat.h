#ifndef FAST_MAT_H
#define FAST_MAT_H

#include <assert.h>
#include <stddef.h>

#ifndef FAST_MAT_TYPE
#define FAST_MAT_TYPE double
#endif /* FAST_MAT_TYPE */

typedef FAST_MAT_TYPE fmat_type;

/* Mangle public symbols with FAST_MAT_TYPE to prevent float/double ABI mismatches */
#define FMAT_CONCAT_INNER(a, b) a##_##b
#define FMAT_CONCAT(a, b) FMAT_CONCAT_INNER(a, b)

#define fmat_create FMAT_CONCAT(fmat_create, FAST_MAT_TYPE)
#define fmat_free FMAT_CONCAT(fmat_free, FAST_MAT_TYPE)
#define fmat_mul FMAT_CONCAT(fmat_mul, FAST_MAT_TYPE)
#define fmat_eye FMAT_CONCAT(fmat_eye, FAST_MAT_TYPE)
#define fmat_add FMAT_CONCAT(fmat_add, FAST_MAT_TYPE)
#define fmat_sub FMAT_CONCAT(fmat_sub, FAST_MAT_TYPE)
#define fmat_scale FMAT_CONCAT(fmat_scale, FAST_MAT_TYPE)
#define fmat_transpose FMAT_CONCAT(fmat_transpose, FAST_MAT_TYPE)
#define fmat_mul_naive FMAT_CONCAT(fmat_mul_naive, FAST_MAT_TYPE)
#define fmat_mul_ikj FMAT_CONCAT(fmat_mul_ikj, FAST_MAT_TYPE)
#define fmat_mul_tiled FMAT_CONCAT(fmat_mul_tiled, FAST_MAT_TYPE)
#define fmat_mul_omp FMAT_CONCAT(fmat_mul_omp, FAST_MAT_TYPE)

typedef enum { FMAT_OK = 0, FMAT_ERR_NULL, FMAT_ERR_DIM, FMAT_ERR_ALIAS } fmat_err;

typedef struct {
    fmat_type *data;
    size_t rows;
    size_t cols;
} Fmat;

#ifdef __cplusplus
extern "C" {
#endif

Fmat fmat_create(size_t rows, size_t cols);
void fmat_free(Fmat *m);
fmat_err fmat_mul(Fmat a, Fmat b, Fmat *c);

Fmat fmat_eye(size_t n);
fmat_err fmat_add(Fmat a, Fmat b, Fmat *c);
fmat_err fmat_sub(Fmat a, Fmat b, Fmat *c);
fmat_err fmat_scale(Fmat a, fmat_type scalar, Fmat *c);
fmat_err fmat_transpose(Fmat a, Fmat *c);

#ifdef FASTMAT_BENCH
fmat_err fmat_mul_naive(Fmat a, Fmat b, Fmat *c);
fmat_err fmat_mul_ikj(Fmat a, Fmat b, Fmat *c);
fmat_err fmat_mul_tiled(Fmat a, Fmat b, Fmat *c);
fmat_err fmat_mul_omp(Fmat a, Fmat b, Fmat *c);
#endif

static inline Fmat fmat_view(fmat_type *data, size_t rows, size_t cols) {
    return (Fmat){.data = data, .rows = rows, .cols = cols};
}

static inline fmat_type fmat_get(Fmat m, size_t r, size_t c) {
    assert(m.data != NULL && r < m.rows && c < m.cols);
    return m.data[r * m.cols + c];
}

static inline void fmat_set(Fmat m, size_t r, size_t c, fmat_type v) {
    assert(m.data != NULL && r < m.rows && c < m.cols);
    m.data[r * m.cols + c] = v;
}

#ifdef __cplusplus
}
#endif

#endif /* FAST_MAT_H */
