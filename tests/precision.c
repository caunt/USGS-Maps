#include "road.h"
#include <criterion/criterion.h>

Test(camera, inverse_projection) {
    Matrix m = {{.98, .23, 510., -.11, 1.4, -343., .00002, .00001, 1}};
    Point p = pt(850, 472);
    cr_assert_lt(length(sub(project(inverse(m), project(m, p)), p)), 1e-8);
    Point a = pt(34.7, 48.3);
    cr_assert_lt(length(sub(lonlat(mercator(a)), a)), 1e-8);
}

Test(correlation, assembly_matches_fft) {
    enum { N = 64 };
    float scene[3 * N * N], film[3 * N * N], fast[BINS], reference[BINS];
    unsigned state = 45;
    for (size_t i = 0; i < 3 * N * N; i++) {
        state = 1664525U * state + 1013904223U;
        scene[i] = (float)(state >> 8) / 16777216.f;
    }
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++)
                film[c * N * N + y * N + x] = scene[c * N * N + ((y + 5) % N) * N + (x - 3 + N) % N];
    const int anchor[] = {22, 22};
    correlate20(fast, film, scene, N, N, anchor, 1);
    correlation_fft(reference, film, scene, N, N, anchor, 1, 20, 10, 3);
    double largest = 0.;
    for (int j = 0; j < BINS; j++)
        largest = fmax(largest, fabs(fast[j] - reference[j]));
    cr_assert_lt(largest, .00001);
    cr_assert_gt(fast[CENTER - 5 * SIDE + 3], .9999);
}

static void check(void *p) {
    limits(p, 10, "synthetic");
}

Test(accuracy, enforces_both_precision_limits) {
    double good[10] = {1, 2, 3, 4, 5, 5, 8, 10, 10, 20};
    double median[10] = {1, 2, 3, 4, 5.01, 5.01, 8, 9, 9, 9};
    double upper[10] = {1, 2, 3, 4, 4, 4, 4, 10.01, 10.01, 10.01};
    cr_assert(attempt(check, good));
    cr_assert_not(attempt(check, median));
    cr_assert_not(attempt(check, upper));
}
