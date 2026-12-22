#include "vision.h"
#include <stdlib.h>
#include <string.h>

static Image channel(Image source, int i) {
    source.p += i * count_pixels(source);

    return source;
}

static Image channels(int w, int h) {
    return (Image){w, h, temporary(area(w, h) * 3, sizeof(float))};
}

static void gradients(Image in, Image x, Image y, bool sobel) {
    int w = in.w, h = in.h;
    float side = sobel ? 1.f : 3.f / 32, center = sobel ? 2.f : 10.f / 32;

    for (int j = 0; j < h; j++) {
        const float *prev = at(in, 0, j ? j - 1 : 1), *row = at(in, 0, j),
                    *next = at(in, 0, j + 1 < h ? j + 1 : h - 2);
        float *gx = at(x, 0, j), *gy = at(y, 0, j);

        for (int i = 0; i < w; i++) {
            int a = i ? i - 1 : 1, b = i + 1 < w ? i + 1 : w - 2;

            gx[i] = side * ((prev[b] - prev[a]) + (next[b] - next[a])) + center * (row[b] - row[a]);
            gy[i] = side * ((next[a] - prev[a]) + (next[b] - prev[b])) + center * (next[i] - prev[i]);
        }
    }
}

static void level(Image src, Image out, double sigma, Descriptor mode, float gain) {
    int w = src.w, h = src.h;
    void *mark = checkpoint();
    Image g = image(w, h), dx = image(w, h), dy = image(w, h), norm = image(w, h),
          neighbours = image(w, h);
    bool fine = mode == FINE, classic = mode <= WIDE || mode == BROAD || mode == MEDIUM;

    gaussian(src, g, sigma, 0, false);
    gradients(g, dx, dy, classic);

    for (size_t i = 0; i < count_pixels(g); i++)
        norm.p[i] = dx.p[i] * dx.p[i] + dy.p[i] * dy.p[i];

    box_filter(norm, neighbours, classic ? 19 : fine ? 11 : mode == CORNER ? 13 : 15);
    Image contrast = {0}, abs2 = {0};

    if (fine) {
        contrast = image(w, h);
        abs2 = image(w, h);
        gaussian(g, contrast, 1.2, 7, false);

        for (size_t i = 0; i < count_pixels(g); i++) {
            contrast.p[i] = g.p[i] - contrast.p[i];
            abs2.p[i] = contrast.p[i] * contrast.p[i];
        }

        box_filter(abs2, abs2, 11);
    }

    Image u = channel(out, 0), v = channel(out, 1), z = channel(out, 2);
    float strength = classic ? .24f : fine ? .42f : mode == CORNER ? .36f : .45f;
    float bias = classic ? 6.f : fine ? .4f : mode == CORNER ? 1.f : .5f;

    for (size_t i = 0; i < count_pixels(g); i++) {
        float x = dx.p[i], y = dy.p[i], p = norm.p[i];
        float weight = 1.f / (p + strength * neighbours.p[i] + bias);
        float extra = fine ? .4f * tanhf(contrast.p[i] / sqrtf(.55f * abs2.p[i] + 1)) : 0;

        u.p[i] += gain * ((x * x - y * y) * weight);
        v.p[i] += gain * (2 * x * y * weight);
        z.p[i] += gain * (p * weight + extra);
    }

    rewind_work(mark);
}

static Image describe(Image source, Descriptor mode) {
    int w = source.w, h = source.h;
    Image out = channels(w, h);
    void *mark = checkpoint();

    if (mode == PRECISE || mode == CORNER || mode == CONTOUR) {
        level(source, out, .64, PRECISE, 1);
        level(source, out, 1.1, PRECISE, .65f);
        Image coarse = image(w, h);

        for (int c = 0; c < 3; c++) {
            Image a = channel(out, c);

            gaussian(a, coarse, 3., 0, false);
            gaussian(a, a, .52, 3, false);

            for (size_t j = 0; j < count_pixels(a); j++)
                a.p[j] -= coarse.p[j];
        }

        if (mode != PRECISE) {
            Image edge = channels(w, h);

            level(source, edge, mode == CORNER ? .8 : .9, mode, 1);

            for (int j = 0; j < 3; j++)
                gaussian(channel(edge, j), channel(edge, j), mode == CORNER ? 2.1 : 2.4, 0, false);

            size_t n = count_pixels(out);

            for (size_t j = 0; j < n; j++) {
                float strength = hypotf(edge.p[j], edge.p[j + n]);
                float scale = mode == CORNER ? sqrtf(fmaxf(0, edge.p[j + 2 * n] - strength)) + .02f
                                             : .3f + strength / (edge.p[j + 2 * n] + .02f);

                for (int k = 0; k < 3; k++)
                    out.p[j + k * n] *= scale;
            }
        }
    } else {
        double sigma = mode == BASIC    ? 1.1
                       : mode == FINE   ? .68
                       : mode == NARROW ? 1.4
                       : mode == WIDE   ? 2.
                       : mode == BROAD  ? 3.
                                        : 2.5;

        level(source, out, sigma, mode, 1);

        for (int j = 0; j < 3; j++)
            gaussian(channel(out, j), channel(out, j), mode == FINE ? .48 : .75, mode == FINE ? 3 : 5,
                     false);
    }

    rewind_work(mark);

    return out;
}

static unsigned char *search_support(Image target, Image film, int r) {
    size_t n = count_pixels(film);
    unsigned char *a = temporary(n, 1), *b = temporary(n, 1);
    int w = film.w, h = film.h;

    if (w <= 2 * r || h <= 2 * r)
        reject("image smaller than search support");

    for (size_t i = 0; i < n; i++)
        a[i] = (target.p[i] > 1 && film.p[i] > 1);

    for (int y = 0; y < h; y++) {
        const unsigned char *p = a + y * w;
        int sum = 0;

        for (int x = 0; x < w; x++) {
            sum += p[x];
            if (x > 2 * r)
                sum -= p[x - 2 * r - 1];

            if (x >= 2 * r)
                b[y * w + x - r] = sum == 2 * r + 1;
        }
    }

    memset(a, 0, n);
    int *sum = temporary((size_t)w, sizeof(int));

    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            sum[x] += b[y * w + x];
            if (y > 2 * r)
                sum[x] -= b[(y - 2 * r - 1) * w + x];

            if (y >= 2 * r)
                a[(y - r) * w + x] = sum[x] == 2 * r + 1;
        }

    discard(sum);
    discard(b);

    return a;
}

static int support(const unsigned char *ok, int step, int n) {
    int sum = 0;

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            sum += ok[i * step + j];

    return sum;
}

static Point *patch_grid(Image target, Image film, int n, int reach, bool held) {
    int w = film.w, h = film.h, rows = h / n, cols = w / n;
    Point *origins = temporary(area(cols, rows), sizeof(Point));
    unsigned char *valid = search_support(target, film, reach + 1);

    for (int y = 0; y < rows; y++)
        for (int x = 0; x < cols; x++) {
            Point *p = origins + y * cols + x;
            *p = pt(-1, -1);
            if (held != reserved(x, y))
                continue;

            int count = support(valid + y * n * w + x * n, w, n);
            if (count >= .99 * n * n) {
                *p = pt(x * n, y * n);
                continue;
            }

            if (!held || !count)
                continue;

            // Reposition the template inside its two-pixel margin. Never reach
            // outside the reserved cell or shorten the displacement search.
            const int shifts_xy[8][2] = {{1, 0}, {0, 1}, {1, 1}, {2, 0}, {0, 2}, {2, 1}, {1, 2}, {2, 2}};

            for (int j = 0; j < 8; j++) {
                int u = x * n + (1 - 2 * (x % 2)) * shifts_xy[j][0],
                    v = y * n + (1 - 2 * (y % 2)) * shifts_xy[j][1];
                if (u + n > w || v + n > h)
                    continue;

                if (support(valid + v * w + u, w, n) >= .99 * n * n) {
                    *p = pt(u, v);
                    break;
                }
            }
        }

    discard(valid);

    return origins;
}

static Image crop(Image src, int x, int y, int w, int h) {
    Image dst = image(w, h);

    for (int j = 0; j < h; j++)
        memcpy(at(dst, 0, j), at(src, x, y + j), (size_t)w * sizeof(float));

    return dst;
}

Costs correlate(Image target, Image film, int pitch, Descriptor mode, bool held, int reach) {
    if ((pitch != 10 && pitch != 5) || film.w != target.w || film.h != target.h ||
        (reach != 10 && reach != 20))
        reject("incompatible correlation grids");

    int n = 240 / pitch, side = reach * 2 + 1;
    int cols = film.w / n, rows = film.h / n, edge = reach + 20;
    // The finer sweep correction has a full search margin and fits the central 21 bins.
    Costs c = {cols, rows, temporary(area(cols, rows) * BINS, sizeof(float)),
               patch_grid(target, film, n, reach, held)};

    enum { BATCH = 36 };

    for (int j = 0; j < rows; j += BATCH)
        for (int i = 0; i < cols; i += BATCH) {
            if (atomic_load(&app.stop))
                reject("stopped");

            int left = imax(0, i * n - edge), top = imax(0, j * n - edge);
            int w = imin(film.w, (i + BATCH) * n + edge) - left,
                h = imin(film.h, (j + BATCH) * n + edge) - top;
            int hits = 0, xy[BATCH * BATCH * 2], positions[BATCH * BATCH];

            for (int y = j; y < imin(rows, j + BATCH); y++)
                for (int x = i; x < imin(cols, i + BATCH); x++) {
                    int idx = y * cols + x;
                    Point p = c.origins[idx];
                    if (p.x < 0)
                        continue;

                    int u = (int)p.x - left + 2, v = (int)p.y - top + 2;
                    if (u < reach || v < reach || u + n - 4 + reach > w || v + n - 4 + reach > h)
                        reject("invalid patch support");

                    xy[2 * hits] = u;
                    xy[2 * hits + 1] = v;
                    positions[hits++] = idx;
                }

            if (!hits)
                continue;

            void *mark = checkpoint();
            Image a = describe(crop(target, left, top, w, h), mode);
            Image b = describe(crop(film, left, top, w, h), mode);
            float *values = temporary(area(side, side) * hits, sizeof(float));
            if (n == 24 && reach == 10)
                correlate20(values, b.p, a.p, h, w, xy, hits);
            else
                correlation_fft(values, b.p, a.p, w, h, xy, hits, n - 4, reach, 3);

            for (int k = 0; k < hits; k++) {
                float *dst = c.values + (size_t)positions[k] * BINS;
                const float *src = values + (size_t)k * side * side;
                if (side == SIDE)
                    memcpy(dst, src, BINS * sizeof(float));
                else
                    for (int y = 0; y < SIDE; y++)
                        memcpy(dst + y * SIDE, src + (y + reach - 10) * side + reach - 10,
                               SIDE * sizeof(float));
            }

            rewind_work(mark);
        }

    return c;
}

void free_costs(Costs *c) {
    discard(c->values);
    discard(c->origins);
    *c = (Costs){0};
}

Costs measure(Image target, Image film, bool held, Costs *precise) {
    Costs a = correlate(target, film, 10, NARROW, held, 10);
    Costs b = correlate(target, film, 10, WIDE, held, 10);
    size_t n = area(a.w, a.h) * BINS;

    for (size_t i = 0; i < n; i++)
        a.values[i] = .25f * (a.values[i] + b.values[i]);

    free_costs(&b);
    Costs d = correlate(target, film, 10, PRECISE, held, 10);

    for (size_t i = 0; i < n; i++)
        a.values[i] += .5f * d.values[i];

    if (precise)
        *precise = d;
    else
        free_costs(&d);

    return a;
}
