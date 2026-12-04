#include "fastmat.h"
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>

static bool near(double a, double b) { return fabs(a - b) < 1e-6; }

int main(void) {
    // 1. Error codes
    Fmat a = fmat_create(2, 3), b = fmat_create(4, 2), c = fmat_create(2, 2);
    assert(fmat_mul(a, b, &c) == FMAT_ERR_DIM);
    assert(fmat_mul(c, c, &c) == FMAT_ERR_ALIAS);
    assert(fmat_mul(a, c, NULL) == FMAT_ERR_NULL);
    fmat_free(&b);

    // 2. Transpose (2x3 -> 3x2) & Get/Set
    fmat_set(a, 0, 1, 5.0);
    fmat_set(a, 1, 2, 9.0);
    Fmat at = fmat_create(3, 2);
    assert(fmat_transpose(a, &at) == FMAT_OK);
    assert(near(fmat_get(at, 1, 0), 5.0) && near(fmat_get(at, 2, 1), 9.0));

    // 3. Add (in-place), Sub, Scale
    assert(fmat_add(a, a, &a) == FMAT_OK);
    assert(near(fmat_get(a, 0, 1), 10.0));
    assert(fmat_scale(a, 0.5, &a) == FMAT_OK);
    assert(near(fmat_get(a, 0, 1), 5.0));
    assert(fmat_sub(a, a, &a) == FMAT_OK);
    assert(near(fmat_get(a, 0, 1), 0.0));

    // 4. All 3 fmat_mul tiers (8=ikj, 64=tiled, 300=omp) using Identity: A * I == A
    size_t sizes[] = {8, 64, 300};
    for (size_t s = 0; s < 3; ++s) {
        size_t n = sizes[s];
        Fmat m = fmat_create(n, n), eye = fmat_eye(n), out = fmat_create(n, n);
        fmat_set(m, 0, n - 1, 42.0);
        fmat_set(m, n - 1, 0, 7.0);
        assert(fmat_mul(m, eye, &out) == FMAT_OK);
        assert(near(fmat_get(out, 0, n - 1), 42.0) && near(fmat_get(out, n - 1, 0), 7.0));
        fmat_free(&m);
        fmat_free(&eye);
        fmat_free(&out);
    }

    fmat_free(&a);
    fmat_free(&at);
    fmat_free(&c);
    printf("ALL TESTS PASSED!\n");
    return 0;
}
