#include "maps.h"
#include <string.h>
// Three displacement rows share each image load. The last vector overlaps
// its predecessor so no load extends past the 40-pixel search row.
#define N 20
#define R 21
#define WIN (N + R - 1)
#define P (WIN + 1)

#if defined(__aarch64__)
typedef float Lane __attribute__((vector_size(16)));

static inline Lane read_lane(const float *p) {
    Lane x;

    memcpy(&x, p, sizeof x);

    return x;
}

static inline Lane dot(Lane sum, Lane x, float a) {
    __asm__("fmla %0.4s, %1.4s, %2.s[0]" : "+w"(sum) : "w"(x), "w"(a));

    return sum;
}
#elif defined(__AVX2__) && defined(__FMA__)
typedef float Lane __attribute__((vector_size(32)));

static inline Lane read_lane(const float *p) {
    Lane x;

    __asm__ volatile("vmovups %1, %0" : "=x"(x) : "m"(*(const float(*)[8])p));

    return x;
}
#else
#error "Build on an AArch64 or x86 AVX2/FMA CPU with native optimizations"
#endif

enum { LANES = sizeof(Lane) / sizeof(float), PACKS = (R + LANES - 1) / LANES };

static inline int start(int i) {
    return i == PACKS - 1 ? R - LANES : i * LANES;
}

typedef struct {
    Lane pack[PACKS];
} SampleRow;

static inline SampleRow load_row(const float *p) {
    SampleRow result;

#pragma GCC unroll 8

    for (int i = 0; i < PACKS; i++)
        result.pack[i] = read_lane(p + start(i));

    return result;
}

// Issue one broadcast per coefficient. Keeping the three row sums in
// separate fields lets the compiler retain the accumulators in registers.
static inline SampleRow update(SampleRow old, SampleRow line, const float *a) {
#if defined(__AVX2__)
    Lane coefficient;

    __asm__ volatile("vbroadcastss %1, %0" : "=x"(coefficient) : "m"(*a));
#endif

#pragma GCC unroll 8

    for (int i = 0; i < PACKS; i++) {
#if defined(__AVX2__)
        __asm__ volatile("vfmadd231ps %1, %2, %0"
                         : "+x"(old.pack[i])
                         : "x"(line.pack[i]), "x"(coefficient));
#else
        old.pack[i] = dot(old.pack[i], line.pack[i], *a);
#endif
    }

    return old;
}

// An image row contributes to one, two or three displacement rows.
// Outside the template support there is no coefficient to multiply.
typedef struct {
    SampleRow first, middle, last;
} Rows;

static inline __attribute__((always_inline)) Rows accumulate_rows(Rows sums, const float *pixels,
                                                                  const float *first,
                                                                  const float *middle,
                                                                  const float *last) {
#pragma GCC unroll 20

    for (int u = 0; u < N; u++) {
        SampleRow line = load_row(pixels + u);

        if (first)
            sums.first = update(sums.first, line, first + u);

        if (middle)
            sums.middle = update(sums.middle, line, middle + u);

        if (last)
            sums.last = update(sums.last, line, last + u);
    }

    return sums;
}

void correlate20(float *restrict out, const float *restrict image, const float *restrict target, int h,
                 int w, const int *positions, int n) {
    size_t plane = (size_t)h * w;

    int workers = imin(parallelism(), 1 + n / 64);

#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)

    for (int block = 0; block < n; block++) {
        int x = positions[2 * block], y = positions[2 * block + 1], k = (R - 1) / 2;

        if (x < k || y < k || x > w - N - k || y > h - N - k)
            continue;

        double avg[3] = {0}, energy = 0;
        float centered[3][N * N];
        // Entries inside the border are all written by the first pass.
        double integral[4][P][P];

        for (int c = 0; c < 4; c++) {
            memset(integral[c][0], 0, sizeof integral[c][0]);

            for (int j = 1; j < P; j++)
                integral[c][j][0] = 0;
        }

        for (int c = 0; c < 3; c++) {
            const float *a = target + c * plane + y * w + x;
            // Float products fit exactly in double, so fma preserves the rounded sum.
            double total = 0;

            for (int r = 0; r < N; r++)
                for (int s = 0; s < N; s++) {
                    double z = a[r * w + s];
                    total += z;
                    energy = fma(z, z, energy);
                }

            double mean = total / (N * N);

            energy -= total * mean;

            for (int r = 0; r < N; r++)
                for (int u = 0; u < N; u++) {
                    float f = (float)(a[r * w + u] - mean);
                    centered[c][r * N + u] = f;
                    avg[c] += f;
                }

            avg[c] /= (N * N);
        }

        for (int r = 0; r < WIN; r++) {
            const float *row = image + (y - k + r) * w + x - k;
            double sum[3] = {0}, square[3] = {0};

            for (int u = 0; u < WIN; u++) {
                for (int c = 0; c < 3; c++) {
                    double z = row[c * plane + u];

                    sum[c] += z;
                    square[c] = fma(z, z, square[c]);
                    integral[c][r + 1][u + 1] = sum[c] + integral[c][r][u + 1];
                }

                integral[3][r + 1][u + 1] = square[0] + square[1] + square[2] + integral[3][r][u + 1];
            }
        }

        // Neither zero variance nor an all-zero search can produce a match.
        if (!(energy > 0) || integral[3][WIN][WIN] == 0) {
            memset(out + (size_t)block * R * R, 0, R * R * sizeof(float));
            continue;
        }

        for (int v = 0; v < R; v += 3) {
            // Image row r contributes to template rows r, r-1 and r-2.
            // Each sum still sees the template in its original order.
            Rows sums = {0};

            for (int c = 0; c < 3; c++) {
                const float *base = image + c * plane + (y - k + v) * w + x - k;
                const float *kernel = centered[c];

                sums = accumulate_rows(sums, base, kernel, NULL, NULL);
                sums = accumulate_rows(sums, base + w, kernel + N, kernel, NULL);

                for (int r = 2; r < N; r++) {
                    const float *current = kernel + r * N;

                    sums = accumulate_rows(sums, base + r * w, current, current - N, current - 2 * N);
                }

                const float *end = kernel + (N - 1) * N;

                sums = accumulate_rows(sums, base + N * w, NULL, end, end - N);
                sums = accumulate_rows(sums, base + (N + 1) * w, NULL, NULL, end);
            }

            SampleRow accums[] = {sums.first, sums.middle, sums.last};

            for (int row = 0; row < 3; row++) {
                float acc[R];
                double product[R], power[R];

                for (int l = 0; l < PACKS; l++)
                    memcpy(acc + start(l), &accums[row].pack[l], sizeof(Lane));

#pragma omp simd

                for (int u = 0; u < R; u++) {
                    double norm = 0, dot = acc[u];

                    for (int c = 0; c < 4; c++) {
                        double sum = integral[c][v + row + N][u + N] - integral[c][v + row][u + N] -
                                     integral[c][v + row + N][u] + integral[c][v + row][u];

                        if (c < 3) {
                            dot -= sum * avg[c];
                            norm -= sum * sum / (N * N);
                        } else
                            norm += sum;
                    }

                    product[u] = dot;
                    power[u] = norm;
                }

                // Keep division and square root in a branch-free vector loop.
                // A flat search patch contributes zero.
#pragma omp simd

                for (int u = 0; u < R; u++) {
                    double norm = power[u];

                    product[u] = norm > 0 ? product[u] : 0;
                    power[u] = norm > 0 ? norm : 1;
                }

#pragma omp simd

                for (int u = 0; u < R; u++)
                    product[u] /= sqrt(power[u] * energy);

#pragma omp simd

                for (int u = 0; u < R; u++) {
                    double z = product[u];

                    out[(size_t)block * R * R + (v + row) * R + u] =
                        (float)(z >= -1 ? (z <= 1 ? z : 1) : -1);
                }
            }
        }
    }
}
