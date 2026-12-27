#include "vision.h"
#include <string.h>

float patch_focus(Image im, int x, int y) {
    const int s = PATCH;
    int x0 = x * s, y0 = y * s;
    double sum = 0, sq = 0, energy = 0;

    for (int j = 0; j < s; j++) {
        const float *p = at(im, x0, y0 + j);

        for (int i = 0; i < s; i++) {
            double v = p[i];

            sum += v;
            sq += v * v;
            if (i) {
                double side = v - p[i - 1];

                energy += side * side;
            }

            if (j) {
                double up = v - p[i - im.w];

                energy += up * up;
            }
        }
    }

    double mean = sum / (s * s);

    return (float)sqrt(energy / (s * (s - 1)) / (sq / (s * s) - mean * mean + 16));
}

bool *training_mask(const Costs *c) {
    bool *keep = temporary(area(c->w, c->h), sizeof(bool));
    int used = 0;

    for (int y = 0; y < c->h; y++)
        for (int x = 0; x < c->w; x++) {
            int i = y * c->w + x;
            if (reserved(x * c->spacing, y * c->spacing) || c->origins[i].x < 0)
                continue;

            for (int k = 0; k < BINS; k++)
                if (c->values[(size_t)i * BINS + k] > 0) {
                    keep[i] = true;
                    used++;
                    break;
                }
        }

    if (used < 30)
        reject("too few training patches");

    return keep;
}

float *quality_weights(Image film, Image target, const Costs *c, const bool *keep) {
    float *q = temporary(area(c->w, c->h), sizeof(float));

    for (int j = 0; j < c->h; j++)
        for (int i = 0; i < c->w; i++)
            if (keep[j * c->w + i]) {
                float focus = patch_focus(film, i, j);
                q[j * c->w + i] = (float)(clamp(focus, .1, 1.) *
                                          clamp(focus / fmax(.35, patch_focus(target, i, j)), .15, 1.1));
            }

    return q;
}

static float *kernel(double sigma, int radius) {
    float *weights = temporary((size_t)(radius * 2 + 1), sizeof(float));
    double sum = 0;

    for (int i = -radius; i <= radius; i++)
        sum += exp(-.5 * i * i / (sigma * sigma));

    for (int i = -radius; i <= radius; i++)
        weights[radius + i] = (float)(exp(-.5 * i * i / (sigma * sigma)) / sum);

    return weights;
}

static inline void accumulate(float *restrict dst, const float *restrict src, float scale, int n) {
    for (int i = 0; i < n; i++)
        dst[i] += src[i] * scale;
}

// Reduce four neighbouring score vectors per store, preserving the
// accumulation order on both axes.
static inline void accumulate_four(float *restrict dst, const float *a, const float *b, const float *c,
                                   const float *d, const float *r, int n) {
    for (int i = 0; i < n; i++) {
        float v = dst[i] + a[i] * r[0];

        v += b[i] * r[1];
        v += c[i] * r[2];
        dst[i] = v + d[i] * r[3];
    }
}

// A block without pixels of its own holds only zeros. Counted, they would
// weaken every peak around it.
static bool votes(const Costs *c, const bool *use, int x, int y, int half) {
    int i = y * c->w + x;

    return use[i] && c->origins[i].x >= 0 && (half < 0 || ((x + y) & 1) == half);
}

static float *pool_rows(const Costs *c, const bool *use, const float *factors, const float *weights,
                        int radius, int half, const bool *needed) {
    int w = c->w, h = c->h;
    int workers = parallelism();
    size_t size = area(w, h) * BINS;
    float *tmp = temporary(size, sizeof(float));

#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)

    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            if (needed && !needed[y * w + x])
                continue;

            float *out = tmp + ((size_t)y * w + x) * BINS;
            const float *p[4];
            float r[4];
            int taps = 0;

            for (int j = imax(0, x - radius); j <= imin(w - 1, x + radius); j++) {
                int i = y * w + j;
                if (!votes(c, use, j, y, half))
                    continue;

                float value = factors ? factors[i] : 1;
                if (value == 0)
                    continue;

                p[taps] = c->values + (size_t)i * BINS;
                r[taps++] = weights[x - j + radius] * value;
                if (taps == 4) {
                    accumulate_four(out, p[0], p[1], p[2], p[3], r, BINS);
                    taps = 0;
                }
            }

            for (int j = 0; j < taps; j++)
                accumulate(out, p[j], r[j], BINS);
        }

    return tmp;
}

// Each score vector is consumed immediately, before moving to the next patch.
static inline void pool_column(const Costs *c, const float *tmp, const float *weights, int radius, int x,
                               int y, int bins, float *restrict d) {
    int w = c->w, h = c->h;
    int j = imax(0, y - radius), end = imin(h, y + radius + 1);
    size_t step = (size_t)w * bins;

    for (; j + 3 < end; j += 4) {
        const float *restrict a = tmp + ((size_t)j * w + x) * bins;
        const float *r = weights + (j - y + radius);

        accumulate_four(d, a, a + step, a + 2 * step, a + 3 * step, r, bins);
    }

    for (; j < end; j++)
        accumulate(d, tmp + ((size_t)j * w + x) * bins, weights[j - y + radius], bins);
}

static float *pool_mass(const Costs *c, const bool *use, const float *factors, const float *weights,
                        int radius, int half) {
    float *out = temporary(area(c->w, c->h), sizeof(float));
    float *rows = temporary(area(c->w, c->h), sizeof(float));

    for (int y = 0; y < c->h; y++)
        for (int x = 0; x < c->w; x++) {
            int i = y * c->w + x;
            if (!votes(c, use, x, y, half))
                continue;

            float value = factors ? factors[i] : 1;

            for (int j = imax(0, x - radius); j <= imin(c->w - 1, x + radius); j++)
                rows[y * c->w + j] += weights[j - x + radius] * value;
        }

    for (int x = 0; x < c->w; x++)
        for (int y = 0; y < c->h; y++) {
            int i = y * c->w + x;
            if (use[i])
                pool_column(c, rows, weights, radius, x, y, 1, out + i);
        }

    discard(rows);

    return out;
}

float *reliability(const Costs *c, const bool *use, const float *quality) {
    size_t n = area(c->w, c->h);
    float *result = temporary(n, sizeof(float));
    const double scales[] = {3.4, 8.};

    for (int pass = 0; pass < 2; pass++) {
        double sigma = scales[pass];
        int r = (int)(sigma * 2.5 + .5);
        float *weights = kernel(sigma, r);
        float *field = pool_rows(c, use, NULL, weights, r, -1, NULL);
        float center = weights[r] * weights[r];

        int workers = parallelism();
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)

        for (int col = 0; col < c->w; col++)
            for (int row = 0; row < c->h; row++) {
                size_t i = (size_t)row * c->w + col;
                if (!use[i])
                    continue;

                const float *a = c->values + i * BINS;
                float b[BINS] = {0};
                pool_column(c, field, weights, r, col, row, BINS, b);
                double mx = 0, my = 0, xx = 0, yy = 0, xy = 0;

                for (int j = 0; j < BINS; j++) {
                    double x = a[j], y = b[j] - center * x;
                    mx += x;
                    my += y;
                    xx += x * x;
                    yy += y * y;
                    xy += x * y;
                }

                xx -= mx * mx / BINS;
                yy -= my * my / BINS;
                xy -= mx * my / BINS;
                result[i] += (float)(xy / sqrt(1e-10 + fmax(0, xx * yy)));
            }

        discard(weights);
        discard(field);
    }

    for (size_t i = 0; i < n; i++) {
        float r = fmaxf(.01f, result[i]);

        result[i] = r * r * (quality ? quality[i] : 1.f);
    }

    return result;
}

static inline float response(float x, bool powered) {
    return powered ? copysignf(cbrtf(x * x), x) : x;
}

// Signed power preserves ordering. Transform record highs to retain the
// first maximum when scores round to a tie, then just the peak's 3x3
// neighbourhood and its strongest competitor.
Shift locate_peak(const float *v, double support, double effective, bool powered) {
    int k = 0;
    float raw = v[0], highest = response(raw, powered);

    for (int j = 1; j < BINS; j++) {
        if (v[j] <= raw)
            continue;

        raw = v[j];
        float value = response(raw, powered);

        if (value > highest) {
            k = j;
            highest = value;
        }
    }

    int x = k % SIDE, y = k / SIDE;
    bool legal = x > 0 && y > 0 && x < SIDE - 1 && y < SIDE - 1;

    x = imax(1, imin(SIDE - 2, x));
    y = imax(1, imin(SIDE - 2, y));
    k = y * SIDE + x;
    float p[9];

    for (int j = 0; j < 9; j++)
        p[j] = response(v[k + (j / 3 - 1) * SIDE + j % 3 - 1], powered);

    double peak = p[4];
    double a = 2 * peak - p[3] - p[5], b = 2 * peak - p[1] - p[7];
    double cross = .25 * (p[2] + p[6] - p[0] - p[8]);
    double dx = .5 * (p[5] - p[3]), dy = .5 * (p[7] - p[1]);
    double det = a * b - cross * cross;
    double u = (b * dx - cross * dy) / fmax(1e-7, det), t = (a * dy - cross * dx) / fmax(1e-7, det);
    float rival = -INFINITY;

    for (int j = 0; j < SIDE; j++)
        for (int i = 0; i < SIDE; i++)
            if (v[j * SIDE + i] > rival && (i - x) * (i - x) + (j - y) * (j - y) > 16)
                rival = v[j * SIDE + i];

    double separation = peak - fmax(-2., response(rival, powered));
    bool ok = legal && fabs(u) < .98 && fabs(t) < .98 && det > 1e-7 && peak > .095 && separation > .03 &&
              det / (a + b + 1e-8) > .0035 && support > .055 && effective >= 8;

    return (Shift){pt(x - 10 + u, y - 10 + t), (float)peak, (float)separation, ok};
}

Shift *estimate(const Costs *c, const bool *use, double sigma, const float *reliable, bool powered,
                int half, const Shift *prior) {
    size_t n = area(c->w, c->h);
    Shift *out = temporary(n, sizeof(Shift));
    void *mark = checkpoint();
    int r = (int)(sigma * 2.5 + .5);
    float *weights = kernel(sigma, r);
    float *support = pool_mass(c, use, NULL, weights, r, half);
    float *mass = support, *mass2 = NULL;

    if (reliable) {
        mass = pool_mass(c, use, reliable, weights, r, half);
        float *sq = temporary(n, sizeof(float));

        for (size_t i = 0; i < n; i++)
            sq[i] = reliable[i] * reliable[i];

        mass2 = pool_mass(c, use, sq, weights, r, half);
    }

    // An extra estimate is only used where the previous one was ambiguous.
    // Keep every input in the convolution, including already resolved neighbours.
    bool *needed = NULL;

    if (prior) {
        // Only these horizontal results enter an unresolved vertical sum.
        needed = temporary(n, sizeof(bool));

        for (int x = 0; x < c->w; x++) {
            int next = 0;

            for (int y = 0; y < c->h; y++) {
                int i = y * c->w + x;

                if (!use[i] || prior[i].ok)
                    continue;

                next = imax(next, y - r);

                while (next < c->h && next <= y + r) {
                    needed[next * c->w + x] = true;
                    next++;
                }
            }
        }
    }

    float *field = pool_rows(c, use, reliable, weights, r, half, needed);
    int workers = parallelism();
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)

    for (int x = 0; x < c->w; x++)
        for (int y = 0; y < c->h; y++) {
            size_t i = (size_t)y * c->w + x;
            if (!use[i] || (prior && prior[i].ok))
                continue;

            double effective = support[i] * 4 * M_PI * sigma * sigma;
            if (mass2)
                effective *= mass[i] * mass[i] / fmax(1e-9, support[i] * mass2[i]);

            float v[BINS] = {0};
            pool_column(c, field, weights, r, x, y, BINS, v);
            float scale = fmaxf(1e-5f, mass[i]);

            for (int j = 0; j < BINS; j++)
                v[j] /= scale;

            out[i] = locate_peak(v, support[i], effective, powered);
        }

    rewind_work(mark);

    return out;
}

// Two disjoint groups of training patches have to find the same peak.
// Keep the existing observations and never use a verification block.
static void merge_peaks(const Costs *c, Shift *chosen, const Shift *a, const Shift *b, bool residual) {
    for (size_t k = 0; k < area(c->w, c->h); k++) {
        if (chosen[k].ok || !a[k].ok || !b[k].ok || length(sub(a[k].d, b[k].d)) > .35)
            continue;

        Point drift = mul(add(a[k].d, b[k].d), .5);

        if (residual) {
            // With two measurements the squared difference divided by
            // four estimates the noise power in their mean.
            double noise = .25 * len2(sub(a[k].d, b[k].d));

            drift = mul(drift, fmax(0., 1. - noise / fmax(1e-12, len2(drift))));
        } else {
            // A new control also needs positive local image evidence.
            int x = (int)lrint(drift.x), y = (int)lrint(drift.y);

            if (c->values[k * BINS + (size_t)(CENTER + y * SIDE + x)] <= 0)
                continue;
        }

        chosen[k] =
            (Shift){drift, fminf(a[k].peak, b[k].peak), fminf(a[k].separation, b[k].separation), true};
    }
}

void confirm_peaks(const Costs *c, const bool *use, Shift *chosen, bool residual) {
    const size_t n = area(c->w, c->h);

    for (int pass = 0; pass < 2; pass++) {
        int available = 0;

        for (size_t i = 0; i < n && available < NEAREST_CONTROLS; i++)
            available += chosen[i].ok;

        if (available >= NEAREST_CONTROLS)
            return;

        void *mark = checkpoint();
        Shift *group[2];

        for (int side = 0; side < 2; side++) {
            float *weights = NULL;

            // On a weak field, weight coherent features within each
            // group independently. No score crosses the split.
            if (pass) {
                bool *selected = temporary(n, sizeof(bool));

                for (int y = 0; y < c->h; y++)
                    for (int x = 0; x < c->w; x++) {
                        int i = y * c->w + x;
                        selected[i] = use[i] && ((x + y) & 1) == side;
                    }

                weights = reliability(c, selected, NULL);
            }

            double radius = pass ? 8. : (residual ? 6. : 3.4);

            group[side] = estimate(c, use, radius, weights, false, side, chosen);
        }

        merge_peaks(c, chosen, group[0], group[1], residual);
        rewind_work(mark);
    }
}

Matches consistent_drift(const Costs *c) {
    void *mark = checkpoint();
    bool *use = training_mask(c);
    Shift *chosen = temporary(area(c->w, c->h), sizeof(Shift));

    confirm_peaks(c, use, chosen, true);
    Matches m = {0};

    for (int j = 0; j < c->h; j++)
        for (int i = 0; i < c->w; i++) {
            int k = j * c->w + i;
            if (chosen[k].ok)
                add_match(&m, add(c->origins[k], pt(11.5, 11.5)), chosen[k].d);
        }

    rewind_keeping(mark, m.a);

    return m;
}

Matches shifts(Image film, Image target, const Costs *c, double sigma, bool adaptive, float **peaks) {
    bool *use = training_mask(c);
    float *quality = quality_weights(film, target, c, use);
    float *weights = reliability(c, use, quality);
    Shift *chosen = estimate(c, use, sigma, weights, false, -1, NULL);

    if (adaptive)
        for (int pass = 0; pass < 2; pass++) {
            Shift *extra = estimate(c, use, pass ? 5. : 3., weights, false, -1, chosen);

            for (size_t i = 0; i < area(c->w, c->h); i++)
                if (!chosen[i].ok)
                    chosen[i] = extra[i];

            discard(extra);
        }

    // A wide window may combine opposite local motions, especially at the
    // ends of a large exposure. Resolve ambiguous peaks only when two
    // narrower, independently supported estimates agree to subpixel accuracy.
    if (sigma * c->spacing >= 12) {
        Shift *mid = estimate(c, use, sigma * 2 / 3, weights, false, -1, chosen);
        Shift *local = estimate(c, use, sigma / 2, weights, false, -1, chosen);

        for (size_t i = 0; i < area(c->w, c->h); i++) {
            if (chosen[i].ok || !mid[i].ok || !local[i].ok)
                continue;

            if (length(sub(mid[i].d, local[i].d)) <= .35) {
                chosen[i] = mid[i];
                chosen[i].d = mul(add(mid[i].d, local[i].d), .5);
            }
        }

        discard(local);
        discard(mid);
    }

    confirm_peaks(c, use, chosen, false);

    Matches m = {0};
    int stride = PATCH * c->spacing;

    for (int j = 0; j < c->h; j++)
        for (int i = 0; i < c->w; i++) {
            int k = j * c->w + i;
            if (chosen[k].ok)
                add_match(&m, pt((i + .5) * stride - .5, (j + .5) * stride - .5),
                          mul(chosen[k].d, c->spacing));
        }

    if (m.n < 30)
        reject("too few independent landmarks (%d controls at %.1f)", m.n, sigma);

    if (peaks) {
        *peaks = temporary(area(m.n, BINS), sizeof(float));
        size_t n = 0;

        for (size_t i = 0; i < area(c->w, c->h); i++)
            if (chosen[i].ok) {
                memcpy(*peaks + n * BINS, c->values + i * BINS, BINS * sizeof(float));
                n++;
            }
    }

    discard(use);
    discard(quality);
    discard(weights);
    discard(chosen);

    return m;
}
