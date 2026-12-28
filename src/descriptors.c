#include "vision.h"
#include <stdlib.h>
#include <string.h>

static Image channel(Image source, int i) {
    source.p += i * count_pixels(source);

    return source;
}

static Image scratch_image(int w, int h, int planes) {
    return (Image){w, h, scratch_array(area(w, h) * planes, sizeof(float))};
}

typedef struct {
    float gain, strength, bias;
    float side, center;
} Response;

static inline void gradient(const float *prev, const float *row, const float *next, int i, int a, int b,
                            float *gx, float *gy, float *power, Response response) {
    float side = response.side, center = response.center;
    float x = side * ((prev[b] - prev[a]) + (next[b] - next[a])) + center * (row[b] - row[a]);
    float y = side * ((next[a] - prev[a]) + (next[b] - prev[b])) + center * (next[i] - prev[i]);

    gx[i] = x;
    gy[i] = y;
    power[i] = x * x + y * y;
}

// Keep only the gradients awaiting their local mean.
static void gradients(Image in, Image out, Image extra, Response response, int size) {
    int w = in.w, h = in.h, r = size / 2, depth = r + 2, next = 0;
    Image dx = image(w, depth), dy = image(w, depth), sums = image(w, imin(h, 2 * r + 2));
    double *totals = temporary(w, sizeof(double));
    float *norm = temporary(w, sizeof(float));
    size_t n = count_pixels(in);

    for (int j = 0; j < h; j++) {
        for (; next < h && next <= j + r + 1; next++) {
            const float *prev = at(in, 0, next ? next - 1 : 1), *row = at(in, 0, next),
                        *below = at(in, 0, next + 1 < h ? next + 1 : h - 2);
            float *gx = at(dx, 0, next % depth), *gy = at(dy, 0, next % depth);

            gradient(prev, row, below, 0, 1, 1, gx, gy, norm, response);
            gradient(prev, row, below, w - 1, w - 2, w - 2, gx, gy, norm, response);
#pragma omp simd

            for (int i = 1; i < w - 1; i++)
                gradient(prev, row, below, i, i - 1, i + 1, gx, gy, norm, response);

            box_sum(norm, at(sums, 0, next % sums.h), w, r);
        }

        box_mean(sums, totals, norm, j, h, size);
        float *gx = at(dx, 0, j % depth), *gy = at(dy, 0, j % depth);
#pragma omp simd

        for (int i = 0; i < w; i++) {
            int k = j * w + i;
            float x = gx[i], y = gy[i], p = x * x + y * y;
            float weight = 1.f / (p + response.strength * norm[i] + response.bias);
            float xx = (x * x - y * y) * weight, xy = 2 * x * y * weight,
                  energy = p * weight + (extra.p ? extra.p[k] : 0.f);

            // The first level writes all channels. Later levels add their contribution.
            if (response.gain == 1.f) {
                out.p[k] = xx;
                out.p[k + n] = xy;
                out.p[k + 2 * n] = energy;
            } else {
                out.p[k] += response.gain * xx;
                out.p[k + n] += response.gain * xy;
                out.p[k + 2 * n] += response.gain * energy;
            }
        }
    }
}

// A tile starts inside the original raster. The blur handles its borders
// locally, without copying each input into a tightly packed image.
typedef struct {
    const float *p;
    int stride;
} Tile;

static void level(Tile src, Image out, double sigma, Descriptor mode, float gain) {
    int w = out.w, h = out.h;
    void *mark = checkpoint();
    Image g = scratch_image(w, h, 1), extra = {0};
    bool fine = mode == FINE, classic = mode <= WIDE || mode == BROAD || mode == MEDIUM;
    Response response = {.gain = gain,
                         .strength = classic          ? .24f
                                     : fine           ? .42f
                                     : mode == CORNER ? .36f
                                                      : .45f,
                         .bias = classic          ? 6.f
                                 : fine           ? .4f
                                 : mode == CORNER ? 1.f
                                                  : .5f,
                         .side = classic ? 1.f : 3.f / 32,
                         .center = classic ? 2.f : 10.f / 32};

    gaussian_rows(src.p, src.stride, g, sigma, 0, false);
    if (fine) {
        extra = scratch_image(w, h, 1);
        Image abs2 = scratch_image(w, h, 1);

        gaussian(g, extra, 1.2, 7, false);

        for (size_t i = 0; i < count_pixels(g); i++) {
            extra.p[i] = g.p[i] - extra.p[i];
            abs2.p[i] = extra.p[i] * extra.p[i];
        }

        box_filter(abs2, abs2, 11);

        for (size_t i = 0; i < count_pixels(g); i++)
            extra.p[i] = .4f * tanhf(extra.p[i] / sqrtf(.55f * abs2.p[i] + 1));
    }

    gradients(g, out, extra, response, classic ? 19 : fine ? 11 : mode == CORNER ? 13 : 15);
    rewind_work(mark);
}

static void emphasize(Tile source, Image out, Descriptor mode) {
    Image edge = scratch_image(out.w, out.h, 3);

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

static Image describe(Tile source, int w, int h, Descriptor mode) {
    Image out = scratch_image(w, h, 3);
    void *mark = checkpoint();

    if (mode == GATHERED) {
        // Between the pixels of half the pitch, a tree still stands apart from
        // its shadow. Take the directions of the edges there, and only then
        // put them on this grid, blurred enough for a search in its steps.
        Image fine = describe(source, 2 * w, 2 * h, FINE);

        for (int c = 0; c < 3; c++) {
            Image a = channel(fine, c), b = channel(out, c);

            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    const float *p = at(a, 2 * x, 2 * y);

                    *at(b, x, y) = .25f * (p[0] + p[1] + p[a.w] + p[a.w + 1]);
                }

            gaussian(b, b, .7, 0, false);
        }
    } else if (mode == PRECISE || mode == CORNER || mode == CONTOUR) {
        level(source, out, .64, PRECISE, 1);
        level(source, out, 1.1, PRECISE, .65f);
        Image coarse = scratch_image(w, h, 1);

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

// A block needs film wherever the search can move it. How dark the film is
// there makes no difference: the edges of a black forest can be matched. The
// map has a picture everywhere, because a missing tile stops the alignment.
static unsigned char *search_support(Image film, int r) {
    size_t n = count_pixels(film);
    unsigned char *a = temporary(n, 1), *b = temporary(n, 1);
    int w = film.w, h = film.h;

    if (w <= 2 * r || h <= 2 * r)
        reject("image smaller than search support");

    for (size_t i = 0; i < n; i++)
        a[i] = film.p[i] > 0;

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

// Nothing but black has no detail of its own. Where less than a fifth of a
// block is lighter, it finds its place no more often than by chance.
static bool too_black(Image picture, int x, int y, int n) {
    int light = 0;

    for (int j = y; j < y + n; j++)
        for (int i = x; i < x + n; i++)
            light += *at(picture, i, j) > 1;

    return light * 5 < n * n;
}

static Point *patch_grid(Image target, Image film, int n, int reach, int spacing, bool held) {
    int w = film.w, h = film.h, rows = h / n, cols = w / n;
    Point *origins = temporary(area(cols, rows), sizeof(Point));
    unsigned char *valid = search_support(film, reach + 1);

    for (int y = 0; y < rows; y++)
        for (int x = 0; x < cols; x++) {
            Point *p = origins + y * cols + x;
            *p = pt(-1, -1);
            if (held != reserved(x * spacing, y * spacing))
                continue;

            if (too_black(film, x * n, y * n, n) || too_black(target, x * n, y * n, n))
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

Costs correlate(Image target, Image film, int pitch, Descriptor mode, bool held, int reach) {
    if ((pitch != 5 && pitch != 10 && pitch != 20) || (pitch == 20 && held) || film.w != target.w ||
        film.h != target.h || (reach != 10 && reach != 20))
        reject("incompatible correlation grids");

    // A 20 m patch spans a complete 2 x 2 group of 10 m patches. All four
    // belong to the same side of the training/verification split.
    int n = imax(PATCH, 240 / pitch), spacing = n * pitch / 240;
    Costs grid = {.w = film.w / n,
                  .h = film.h / n,
                  .patch = n,
                  .reach = reach,
                  .spacing = spacing,
                  .origins = patch_grid(target, film, n, reach, spacing, held)};

    return rescore(grid, target, film, mode);
}

// The map shows deep shadow as plain black. Keep only the patches with black
// in them or right beside them, on a map with a finer pitch than the grid.
Costs shaded_patches(Costs grid, Image map, int zoom) {
    size_t n = area(grid.w, grid.h);
    int side = grid.patch * zoom, margin = grid.reach + 1;
    Point *origins = temporary(n, sizeof(Point));

    for (size_t i = 0; i < n; i++) {
        int u = (int)grid.origins[i].x * zoom, v = (int)grid.origins[i].y * zoom;

        origins[i] = pt(-1, -1);

        for (int y = imax(0, v - margin); u >= 0 && y < imin(map.h, v + side + margin); y++)
            for (int x = imax(0, u - margin); x < imin(map.w, u + side + margin); x++)
                if (*at(map, x, y) <= 1)
                    origins[i] = grid.origins[i];
    }

    grid.origins = origins;
    grid.values = NULL;

    return grid;
}

// Training scores of 10 m patches, from the edges in pictures of 5 m pixels.
Costs gathered_scores(Image target, Image film) {
    void *mark = checkpoint();
    Image a = reduce_image(target, 2), b = reduce_image(film, 2);
    Costs grid = {.w = b.w / PATCH,
                  .h = b.h / PATCH,
                  .patch = PATCH,
                  .reach = 10,
                  .spacing = 1,
                  .origins = patch_grid(a, b, PATCH, 10, 1, false)};

    rewind_keeping(mark, grid.origins);

    return rescore(grid, target, film, GATHERED);
}

// Different descriptors on the same image pair have identical patch support,
// including when the order of the two images is reversed.
enum { BATCH = 36 };

typedef struct {
    Costs cost;
    Image target, film;
    Descriptor mode;
    float keep, add_weight;
    DetailScores *details;
} Batch;

static void score_batch(int index, void *context) {
    const Batch *batch = context;
    Costs c = batch->cost;
    Image film = batch->film, target = batch->target;
    DetailScores *details = batch->details;
    Descriptor mode = batch->mode;
    float keep = batch->keep, add_weight = batch->add_weight;
    int n = c.patch, reach = c.reach, edge = reach + 20, cols = c.w, rows = c.h;
    int blocks = (cols + BATCH - 1) / BATCH;
    int i = index % blocks * BATCH, j = index / blocks * BATCH;

    if (scan_stopped())
        reject("stopped");

    // Gathered edges come from pictures of half the pitch.
    int zoom = mode == GATHERED ? 2 : 1;
    int left = imax(0, i * n - edge), top = imax(0, j * n - edge);
    int w = imin(film.w / zoom, (i + BATCH) * n + edge) - left,
        h = imin(film.h / zoom, (j + BATCH) * n + edge) - top;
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
        return;

    void *mark = checkpoint();
    Tile map = {at(target, zoom * left, zoom * top), target.w},
         scan = {at(film, zoom * left, zoom * top), film.w};
    Image a = describe(map, w, h, mode), b = describe(scan, w, h, mode);
    float *values = scratch_array((size_t)BINS * hits, sizeof(float));

    if (n == 24 && reach == 10)
        correlate20(values, b.p, a.p, h, w, xy, hits);
    else
        correlation_fft(values, b.p, a.p, w, h, xy, hits, n - 4, SIDE / 2, 3);

    float *reverse = NULL;

    if (details) {
        // Preserve the unblended precise scores for the two-way check.
        reverse = scratch_array((size_t)BINS * hits, sizeof(float));
        correlate20(reverse, a.p, b.p, h, w, xy, hits);
    }

    // Combine each tile while the new scores are still in cache.
    for (int k = 0; k < hits; k++) {
        size_t base = (size_t)positions[k] * BINS;
        float *dst = c.values + base;
        const float *src = values + (size_t)k * BINS;

        if (details)
            for (int u = 0; u < BINS; u++)
                details->symmetric[base + u] = .5f * (src[u] + reverse[(k + 1) * BINS - 1 - u]);

        if (keep == 0 && add_weight == 1)
            memcpy(dst, src, BINS * sizeof(float));
        else if (keep == add_weight) {
            for (int u = 0; u < BINS; u++)
                dst[u] = keep * (dst[u] + src[u]);
        } else {
            for (int u = 0; u < BINS; u++)
                dst[u] = keep * dst[u] + add_weight * src[u];
        }
    }

    if (details) {
        discard(reverse);
        emphasize(map, a, CORNER);
        emphasize(scan, b, CORNER);
        correlate20(values, b.p, a.p, h, w, xy, hits);

        for (int k = 0; k < hits; k++)
            memcpy(details->corners + (size_t)positions[k] * BINS, values + (size_t)k * BINS,
                   BINS * sizeof(float));
    }

    rewind_work(mark);
}

void blend_scores(Costs c, Image target, Image film, Descriptor mode, float keep, float add_weight,
                  DetailScores *details) {
    size_t total = area(c.w, c.h);

    if (details) {
        details->symmetric = temporary(total * BINS, sizeof(float));
        details->corners = temporary(total * BINS, sizeof(float));
    }

    // A patch belongs to one batch, including its reverse and corner
    // measurements. Share the worker pool with the outer camera windows.
    Batch work = {c, target, film, mode, keep, add_weight, details};
    int nx = (c.w + BATCH - 1) / BATCH, ny = (c.h + BATCH - 1) / BATCH;

    parallel_for(nx * ny, score_batch, &work);
}

Costs rescore(Costs grid, Image target, Image film, Descriptor mode) {
    size_t total = area(grid.w, grid.h);

    if (grid.values) {
        Point *copy = scratch_array(total, sizeof(Point));

        memcpy(copy, grid.origins, total * sizeof(Point));
        grid.origins = copy;
    }

    grid.values = temporary(total * BINS, sizeof(float));
    blend_scores(grid, target, film, mode, 0, 1, NULL);

    return grid;
}

void free_costs(Costs *c) {
    discard(c->values);
    discard(c->origins);
    *c = (Costs){0};
}

Costs measure(Image target, Image film, int pitch, bool held, DetailScores *details) {
    Costs a = correlate(target, film, pitch, NARROW, held, 10);

    blend_scores(a, target, film, WIDE, .25f, .25f, NULL);
    blend_scores(a, target, film, PRECISE, 1.f, .5f, details);

    return a;
}
