#include "maps.h"
#include <string.h>
// Three displacement rows per iteration. The last vector overlaps the preceding
// one so the kernel never reads beyond a 40-pixel search row.
#define N 20
#define R 21
#define WIN (N + R - 1)
#define P (WIN + 1)

#if defined(__aarch64__)
typedef float Lane __attribute__((vector_size(16)));

static inline Lane dot(Lane sum, const float *p, float a) {
    Lane x;

    // Keep the load adjacent to its FMA so GCC does not spill the
    // overlapping inputs of the unrolled loop to the stack.
    __asm__("ldr %q1, %2\n\t"
            "fmla %0.4s, %1.4s, %3.s[0]"
            : "+w"(sum), "=&w"(x)
            : "m"(*(const float(*)[4])p), "w"(a));

    return sum;
}
#elif defined(__AVX2__) && defined(__FMA__)
typedef float Lane __attribute__((vector_size(32)));

static inline Lane dot(Lane sum, const float *p, float a) {
    Lane k = (Lane){a, a, a, a, a, a, a, a};

    __asm__("vfmadd231ps %2, %1, %0" : "+x"(sum) : "x"(k), "m"(*(const float(*)[8])p));

    return sum;
}
#else
#error "Build on an AArch64 or x86 AVX2/FMA CPU with native optimizations"
#endif

enum { LANES = sizeof(Lane) / sizeof(float), PACKS = (R + LANES - 1) / LANES };

static inline int start(int i) {
    return i == PACKS - 1 ? R - LANES : i * LANES;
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
            const float *b = image + c * plane + (y - k) * w + x - k;
            double total = 0;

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
                    centered[c][r * N + u] = f;
                    avg[c] += f;
                }

            avg[c] /= (N * N);

            for (int r = 0; r < WIN; r++) {
                double sum = 0, sq = 0;

                for (int s = 0; s < WIN; s++) {
                    double z = b[r * w + s];

                    sum += z;
                    sq += z * z;
                    integral[c][r + 1][s + 1] = sum + integral[c][r][s + 1];
                    integral[3][r + 1][s + 1] = c ? integral[3][r + 1][s + 1] + sq : sq;
                }
            }
        }

        for (int r = 0; r < WIN; r++)
            for (int s = 0; s < WIN; s++)
                integral[3][r + 1][s + 1] += integral[3][r][s + 1];

        for (int v = 0; v < R; v += 3) {
            Lane accums[3][PACKS] = {0};

            for (int c = 0; c < 3; c++) {
                const float *b = image + c * plane + (y - k + v) * w + x - k;

                for (int r = 0; r < N; r++) {
                    for (int u = 0; u < N; u++) {
                        const float a = centered[c][r * N + u];
                        const float *q = b + r * w + u;
#if defined(__clang__)
#pragma clang loop unroll(full)
#else
#pragma GCC unroll 8
#endif

                        for (int row = 0; row < 3; row++) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#else
#pragma GCC unroll 8
#endif

                            for (int l = 0; l < PACKS; l++)
                                accums[row][l] = dot(accums[row][l], q + row * w + start(l), a);
                        }
                    }
                }
            }

            for (int row = 0; row < 3; row++) {
                float acc[R];

                for (int l = 0; l < PACKS; l++)
                    memcpy(acc + start(l), &accums[row][l], sizeof(Lane));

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

                    out[(size_t)block * R * R + (v + row) * R + u] = (float)clamp(z, -1., 1.);
                }
            }
        }
    }
}
