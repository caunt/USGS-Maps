#include "vision.h"
#include <string.h>

Image image(int w, int h) {
    if (w <= 0 || h <= 0 || area(w, h) > MAX_RASTER_PIXELS)
        reject("invalid raster dimensions %d x %d", w, h);

    return (Image){w, h, temporary(area(w, h), sizeof(float))};
}

float linear(Image a, double x, double y) {
    x = clamp(x, 0, a.w - 1);
    y = clamp(y, 0, a.h - 1);
    int i = (int)x, j = (int)y;
    int k = imin(a.w - 1, i + 1), l = imin(a.h - 1, j + 1);
    double u = x - i, v = y - j;

    return (float)((*at(a, i, j) * (1 - u) + *at(a, k, j) * u) * (1 - v) +
                   (*at(a, i, l) * (1 - u) + *at(a, k, l) * u) * v);
}

float sample(Image a, double x, double y) {
    if (!(x > -1 && x < a.w && y > -1 && y < a.h))
        return 0;

    int i = (int)floor(x), j = (int)floor(y);
    double u = x - i, v = y - j;
    double nw = 0, ne = 0, sw = 0, se = 0;

    if (j >= 0) {
        if (i >= 0)
            nw = *at(a, i, j);

        if (i + 1 < a.w)
            ne = *at(a, i + 1, j);
    }

    if (j + 1 < a.h) {
        if (i >= 0)
            sw = *at(a, i, j + 1);

        if (i + 1 < a.w)
            se = *at(a, i + 1, j + 1);
    }

    return (float)(nw * (1 - v) * (1 - u) + ne * (1 - v) * u + sw * v * (1 - u) + se * v * u);
}

// Adjacent output rows usually interpolate between the same two source
// rows. Keep the horizontal pass in double precision until the final mix.
void blend_levels(Image weights, Image out, Image base, Image low, Image high) {
    int w = out.w;
    int next = 0;
    double dx = (double)weights.w / w, dy = (double)weights.h / out.h;
    double *rows = scratch_array(2 * (size_t)w, sizeof(double));

    for (int y = 0; y < out.h; y++) {
        double pos = clamp((y + .5) * dy - .5, 0, weights.h - 1);
        int top = (int)pos, bottom = imin(top + 1, weights.h - 1);
        double v = pos - top;

        for (; next <= bottom; next++) {
            const float *p = at(weights, 0, next);
            double *r = rows + (next % 2) * w;

            for (int x = 0; x < w; x++) {
                double col = clamp((x + .5) * dx - .5, 0, weights.w - 1);
                int a = (int)col, b = imin(a + 1, weights.w - 1);
                double u = col - a;

                r[x] = p[a] * (1 - u) + p[b] * u;
            }
        }

        const double *a = rows + (top % 2) * w, *b = rows + (bottom % 2) * w;
        float *line = at(out, 0, y);

        for (int x = 0; x < w; x++) {
            float amount = (float)(a[x] * (1 - v) + b[x] * v);
            int k = y * w + x;

            line[x] = base.p ? base.p[k] + (high.p[k] - low.p[k]) * amount : amount;
        }
    }

    discard(rows);
}

Image resize(Image src, int w, int h) {
    Image out = image(w, h);
    double dx = (double)src.w / w, dy = (double)src.h / h;

    if (w >= src.w && h >= src.h) {
        if (w == src.w && h == src.h) {
            memcpy(out.p, src.p, count_pixels(out) * sizeof(float));

            return out;
        }

        blend_levels(src, out, (Image){0}, (Image){0}, (Image){0});
    } else if (src.w % w == 0 && src.h % h == 0) {
        int sx = src.w / w, sy = src.h / h;

        for (int j = 0; j < h; j++)
            for (int i = 0; i < w; i++) {
                float sum = 0;

                for (int y = 0; y < sy; y++) {
                    float *p = at(src, i * sx, j * sy + y);

                    for (int x = 0; x < sx; x++)
                        sum += p[x];
                }

                *at(out, i, j) = sum / (float)(sx * sy);
            }
    } else {
        // Each horizontal interval has at most two partial source pixels.
        typedef struct {
            int start, end;
        } Span;

        Span *columns = temporary((size_t)w, sizeof *columns);
        float *weights = temporary((size_t)src.w + 2 * (size_t)w, sizeof(float));
        float *row = temporary((size_t)w, sizeof(float));
        size_t pos = 0;

        for (int i = 0; i < w; i++) {
            double left = i * dx, right = (i + 1) * dx;

            columns[i] = (Span){(int)left, imin(src.w, (int)ceil(right))};

            for (int k = columns[i].start; k < columns[i].end; k++)
                weights[pos++] = (float)((fmin(right, k + 1.) - fmax(left, k)) / dx);
        }

        // A boundary row can contribute to two successive output rows.
        int last = -1;

        for (int j = 0; j < h; j++) {
            double top = j * dy, bottom = (j + 1) * dy;

            for (int k = (int)top; k < imin(src.h, (int)ceil(bottom)); k++) {
                if (k != last) {
                    const float *source = at(src, 0, k);

                    pos = 0;

                    for (int i = 0; i < w; i++) {
                        float sum = 0;

                        for (int x = columns[i].start; x < columns[i].end; x++)
                            sum += source[x] * weights[pos++];

                        row[i] = sum;
                    }

                    last = k;
                }

                float weight = (float)((fmin(bottom, k + 1.) - fmax(top, k)) / dy);
                float *p = at(out, 0, j);

                for (int i = 0; i < w; i++)
                    p[i] += row[i] * weight;
            }
        }

        discard(columns);
        discard(row);
        discard(weights);
    }

    return out;
}

Image reduce_image(Image src, int factor) {
    return resize(src, imax(1, src.w / factor), imax(1, src.h / factor));
}

static int reflect(int x, int w) {
    if (x >= 0 && x < w)
        return x;

    if (w < 2)
        return 0;

    x = abs(x) % (2 * w - 2);

    return x < w ? x : 2 * w - 2 - x;
}

// The last vector can overlap the previous one. Input and output rows
// are always distinct, so each pixel uses exactly the same kernel taps.
#ifdef __AVX2__
typedef float Pixels __attribute__((vector_size(32), aligned(1), may_alias));
#else
typedef float Pixels __attribute__((vector_size(16), aligned(1), may_alias));
#endif

static inline Pixels get_pixels(const float *p) {
    return *(const Pixels *)p;
}

static inline void blur_row(float *restrict dest, int w, const float *const *rows, const float *weights,
                            int r) {
    enum { LANES = sizeof(Pixels) / sizeof(float), COUNT = 8, WIDTH = LANES * COUNT };

    if (w >= WIDTH) {
        for (int i = 0; i < w; i += WIDTH) {
            int x = imin(i, w - WIDTH);
            Pixels sums[COUNT];
#pragma GCC unroll 8

            for (int p = 0; p < COUNT; p++)
                sums[p] = get_pixels(rows[0] + x + LANES * p) * weights[0];

            for (int j = 1; j <= r; j++) {
                const float *a = rows[-j] + x, *b = rows[j] + x;
#pragma GCC unroll 8

                for (int p = 0; p < COUNT; p++)
                    sums[p] += (get_pixels(a + p * LANES) + get_pixels(b + p * LANES)) * weights[j];
            }

#pragma GCC unroll 8

            for (int p = 0; p < COUNT; p++)
                *(Pixels *)(dest + x + p * LANES) = sums[p];
        }

        return;
    }

    for (int x = 0; x < w; x++) {
        float v = rows[0][x] * weights[0];

        for (int j = 1; j <= r; j++)
            v += (rows[-j][x] + rows[j][x]) * weights[j];

        dest[x] = v;
    }
}

void gaussian(Image src, Image out, double sigma, int size, bool zero) {
    if (src.w != out.w || src.h != out.h)
        reject("bad blur dimensions");

    gaussian_rows(src.p, src.w, out, sigma, size, zero);
}

void gaussian_rows(const float *source, int stride, Image out, double sigma, int size, bool zero) {
    if (stride < out.w || !(sigma > 0))
        reject("bad blur dimensions");

    int r = size ? size / 2 : ((int)lrint(8 * sigma + 1) | 1) / 2;

    if (r <= 0) {
        if (source != out.p)
            for (int j = 0; j < out.h; j++)
                memcpy(at(out, 0, j), source + (size_t)j * stride, (size_t)out.w * sizeof(float));

        return;
    }

    if (r > 4096)
        reject("bad blur radius");

    float *kernel = temporary((size_t)r + 1, sizeof(float));
    double sum = 0;

    for (int i = 0; i <= r; i++) {
        double g = exp(-.5 * i * i / (sigma * sigma));

        kernel[i] = (float)g;
        sum += i ? 2 * g : g;
    }

    for (int i = 0; i <= r; i++)
        kernel[i] = (float)(kernel[i] / sum);

    int w = out.w, h = out.h;
    // Once a row leaves the vertical filter it can be overwritten, even
    // when the input and output are the same image.
    Image tmp = image(w, imin(h, 2 * r + 1));
    float *row = temporary((size_t)w + 2 * r, sizeof(float));
    float *empty = zero ? temporary((size_t)w, sizeof(float)) : NULL;
    const float **lines = temporary((size_t)r * 2 + 1, sizeof(float *));
    int next = 0;

    for (int y = 0; y < h; y++) {
        for (; next < h && next <= y + r; next++) {
            float *t = at(tmp, 0, next % tmp.h);
            const float *p = source + (size_t)next * stride;

            memcpy(row + r, p, (size_t)w * sizeof(float));
            if (!zero)
                for (int k = 1; k <= r; k++) {
                    row[r - k] = p[reflect(-k, w)];
                    row[w - 1 + r + k] = p[reflect(w - 1 + k, w)];
                }

            for (int j = 0; j <= 2 * r; j++)
                lines[j] = row + j;

            blur_row(t, w, lines + r, kernel, r);
        }

        for (int j = -r; j <= r; j++)
            lines[j + r] =
                zero && (y + j < 0 || y + j >= h) ? empty : at(tmp, 0, reflect(y + j, h) % tmp.h);

        blur_row(at(out, 0, y), w, lines + r, kernel, r);
    }

    discard(lines);
    discard(empty);
    discard(row);
    discard(tmp.p);
    discard(kernel);
}

void box_sum(const float *p, float *q, int w, int r) {
    double sum = 0;

    for (int j = -r; j <= r; j++)
        sum += p[reflect(j, w)];

    int x = 0;

    for (; x < imin(w, r); x++) {
        q[x] = (float)sum;
        sum += (double)p[reflect(x + r + 1, w)] - p[reflect(x - r, w)];
    }

    for (; x < w - r - 1; x++) {
        q[x] = (float)sum;
        sum += (double)p[x + r + 1] - p[x - r];
    }

    for (; x < w; x++) {
        q[x] = (float)sum;
        sum += (double)p[reflect(x + r + 1, w)] - p[x - r];
    }
}

void box_mean(Image tmp, double *totals, float *q, int y, int h, int size) {
    int w = tmp.w, r = size / 2;

    if (!y)
        for (int j = -r; j <= r; j++) {
            const float *p = at(tmp, 0, reflect(j, h) % tmp.h);

            for (int x = 0; x < w; x++)
                totals[x] += p[x];
        }

    const float *a = at(tmp, 0, reflect(y - r, h) % tmp.h),
                *b = at(tmp, 0, reflect(y + r + 1, h) % tmp.h);

    for (int x = 0; x < w; x++) {
        q[x] = (float)(totals[x] / (size * size));
        totals[x] += (double)b[x] - a[x];
    }
}

void box_filter(Image src, Image dst, int size) {
    int w = src.w, h = src.h, r = size / 2;
    Image tmp = image(w, imin(h, 2 * r + 2));
    double *totals = temporary((size_t)w, sizeof(double));
    int next = 0;

    for (int y = 0; y < h; y++) {
        for (; next < h && next <= y + r + 1; next++) {
            const float *p = at(src, 0, next);
            float *q = at(tmp, 0, next % tmp.h);

            box_sum(p, q, w, r);
        }

        box_mean(tmp, totals, at(dst, 0, y), y, h, size);
    }

    discard(tmp.p);
    discard(totals);
}

void normal_filter(double *out, const double *src, int n, double sigma) {
    int r = (int)floor(4 * sigma + .5);
    double *weights = temporary((size_t)r + 1, sizeof(double));
    double sum = 0;

    for (int i = 0; i <= r; i++) {
        weights[i] = exp(-.5 * i * i / (sigma * sigma));
        sum += weights[i] * (i ? 2 : 1);
    }

    for (int i = 0; i < n; i++) {
        double v = 0;

        for (int j = -r; j <= r; j++) {
            int k = (i + j) % (2 * n);

            if (k < 0)
                k += 2 * n;

            v += weights[abs(j)] * src[k < n ? k : 2 * n - 1 - k];
        }

        out[i] = v / sum;
    }

    discard(weights);
}

Image warp_image(Image source, Matrix map, int w, int h) {
    Image dst = image(w, h);

    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            Point p = project(map, pt(x, y));
            *at(dst, x, y) = sample(source, nearbyint(p.x * 32) / 32, nearbyint(p.y * 32) / 32);
        }

    return dst;
}
