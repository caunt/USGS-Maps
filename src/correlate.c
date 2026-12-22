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

    __asm__("vmovups %1, %0" : "=x"(x) : "m"(*(const float(*)[8])p));

    return x;
}

static inline Lane dot(Lane sum, Lane x, float a) {
    Lane v = (Lane){a, a, a, a, a, a, a, a};

    __asm__("vfmadd231ps %1, %2, %0" : "+x"(sum) : "x"(x), "x"(v));

    return sum;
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

static inline SampleRow update(SampleRow old, SampleRow line, float a) {
#pragma GCC unroll 8

    for (int i = 0; i < PACKS; i++)
        old.pack[i] = dot(old.pack[i], line.pack[i], a);

    return old;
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
        float centered[3][N * (N + 4)];
        // Entries inside the border are all written by the first pass.
        double integral[4][P][P];

        for (int c = 0; c < 4; c++) {
            memset(integral[c][0], 0, sizeof integral[c][0]);

            for (int j = 1; j < P; j++)
                integral[c][j][0] = 0;
        }

        for (int c = 0; c < 3; c++) {
            const float *a = target + c * plane + y * w + x;
            double total = 0;

            // Zero padding lets all three shifts use the same branch-free loop.
            memset(centered[c], 0, 2 * N * sizeof(float));
            memset(centered[c] + (N + 2) * N, 0, 2 * N * sizeof(float));

            for (int r = 0; r < N; r++)
                for (int s = 0; s < N; s++) {
                    double z = a[r * w + s];
                    total += z;
                    energy += z * z;
                }

            double mean = total / (N * N);

            energy -= total * mean;

            for (int r = 0; r < N; r++)
                for (int u = 0; u < N; u++) {
                    float f = (float)(a[r * w + u] - mean);
                    centered[c][(r + 2) * N + u] = f;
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
                    square[c] += z * z;
                    integral[c][r + 1][u + 1] = sum[c] + integral[c][r][u + 1];
                }

                integral[3][r + 1][u + 1] = square[0] + square[1] + square[2] + integral[3][r][u + 1];
            }
        }

        // Neither zero variance nor an all-zero search can produce a match.
        if (energy <= 0 || integral[3][WIN][WIN] == 0) {
            memset(out + (size_t)block * R * R, 0, R * R * sizeof(float));
            continue;
        }

        for (int v = 0; v < R; v += 3) {
            // Image row r contributes to template rows r, r-1 and r-2.
            // Each sum still sees the template in its original order.
            SampleRow first = {0}, middle = {0}, last = {0};

            for (int c = 0; c < 3; c++) {
                const float *base = image + c * plane + (y - k + v) * w + x - k;

                for (int r = 0; r < N + 2; r++)
                    for (int u = 0; u < N; u++) {
                        SampleRow line = load_row(base + r * w + u);
                        first = update(first, line, centered[c][(r + 2) * N + u]);
                        middle = update(middle, line, centered[c][(r + 1) * N + u]);
                        last = update(last, line, centered[c][r * N + u]);
                    }
            }

            SampleRow accums[] = {first, middle, last};

            for (int row = 0; row < 3; row++) {
                float acc[R];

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

                    double z = norm > 0 && energy > 0 ? dot / sqrt(norm * energy) : 0;

                    out[(size_t)block * R * R + (v + row) * R + u] =
                        (float)(z >= -1 ? (z <= 1 ? z : 1) : -1);
                }
            }
        }
    }
}
