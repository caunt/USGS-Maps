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

static void emphasize(Image source, Image out, Descriptor mode) {
    Image edge = channels(source.w, source.h);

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

    discard(edge.p);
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

        if (mode != PRECISE)
            emphasize(source, out, mode);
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

    int n = 240 / pitch;
    Costs grid = {.w = film.w / n,
                  .h = film.h / n,
                  .patch = n,
                  .reach = reach,
                  .origins = patch_grid(target, film, n, reach, held)};

    return rescore(grid, target, film, mode);
}

// Different descriptors on the same image pair have identical patch support,
// including when the order of the two images is reversed.
static Costs score_grid(Costs c, Image target, Image film, Descriptor mode, DetailScores *details) {
    int n = c.patch, reach = c.reach, edge = reach + 20, cols = c.w, rows = c.h;
    size_t total = area(cols, rows);

    if (c.values) {
        Point *copy = temporary(total, sizeof(Point));

        memcpy(copy, c.origins, total * sizeof(Point));
        c.origins = copy;
    }

    c.values = temporary(total * BINS, sizeof(float));
    if (details) {
        details->symmetric = temporary(total * BINS, sizeof(float));
        details->corners = temporary(total * BINS, sizeof(float));
    }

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
            Image map = crop(target, left, top, w, h), scan = crop(film, left, top, w, h);
            Image a = describe(map, mode), b = describe(scan, mode);
            float *values = temporary((size_t)BINS * hits, sizeof(float));
            if (n == 24 && reach == 10)
                correlate20(values, b.p, a.p, h, w, xy, hits);
            else
                correlation_fft(values, b.p, a.p, w, h, xy, hits, n - 4, SIDE / 2, 3);

            for (int k = 0; k < hits; k++)
                memcpy(c.values + (size_t)positions[k] * BINS, values + (size_t)k * BINS,
                       BINS * sizeof(float));

            if (details) {
                // Score both directions and the corners before releasing the
                // gradients. Each score uses the same reserved pixels.
                correlate20(values, a.p, b.p, h, w, xy, hits);

                for (int k = 0; k < hits; k++) {
                    size_t base = (size_t)positions[k] * BINS;

                    for (int u = 0; u < BINS; u++)
                        details->symmetric[base + u] =
                            .5f * (c.values[base + u] + values[k * BINS + BINS - 1 - u]);
                }

                emphasize(map, a, CORNER);
                emphasize(scan, b, CORNER);
                correlate20(values, b.p, a.p, h, w, xy, hits);

                for (int k = 0; k < hits; k++)
                    memcpy(details->corners + (size_t)positions[k] * BINS, values + (size_t)k * BINS,
                           BINS * sizeof(float));
            }

            rewind_work(mark);
        }

    return c;
}

Costs rescore(Costs grid, Image target, Image film, Descriptor mode) {
    return score_grid(grid, target, film, mode, NULL);
}

void free_costs(Costs *c) {
    discard(c->values);
    discard(c->origins);
    *c = (Costs){0};
}

Costs measure(Image target, Image film, bool held, DetailScores *details) {
    Costs a = correlate(target, film, 10, NARROW, held, 10);
    Costs b = rescore(a, target, film, WIDE);
    size_t n = area(a.w, a.h) * BINS;

    for (size_t i = 0; i < n; i++)
        a.values[i] = .25f * (a.values[i] + b.values[i]);

    free_costs(&b);
    Costs d = score_grid(a, target, film, PRECISE, details);

    for (size_t i = 0; i < n; i++)
        a.values[i] += .5f * d.values[i];

    free_costs(&d);

    return a;
}
