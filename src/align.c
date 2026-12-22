#include "vision.h"
#include <gdal.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int x, y;
    double priority;
} Start;

static int compare_start(const void *a, const void *b) {
    const Start *p = a, *q = b;

    if (p->priority != q->priority)
        return p->priority < q->priority ? -1 : 1;

    return p->y == q->y ? p->x - q->x : p->y - q->y;
}

static int step_size(int n) {
    if (n <= 7200)
        return n;

    int parts = (n + 4895) / 4896;

    return ((n + parts * 144 - 1) / (parts * 144)) * 144;
}

static double taper(double x) {
    return .5 + .5 * sin(clamp(x / 1152., -1, 1) * M_PI / 2);
}

static double blending(const Frame *whole, const Frame *part, Point p) {
    Bounds core = part->core;
    double weight = 1;

    if (core.left > whole->origin.x)
        weight *= taper(p.x - core.left);

    if (core.top > whole->origin.y)
        weight *= taper(p.y - core.top);

    if (core.right < whole->origin.x + whole->w)
        weight *= taper(core.right - p.x);

    if (core.bottom < whole->origin.y + whole->h)
        weight *= taper(core.bottom - p.y);

    return weight;
}

static void combine(const Frame *f, const Frame *part, Point *dest, const Point *source,
                    double *weights) {
    Grid g = part->camera.grid;
    int x0 = (int)(part->origin.x - f->origin.x) / GAP, y0 = (int)(part->origin.y - f->origin.y) / GAP;

    for (int y = 0; y < g.h; y++)
        for (int x = 0; x < g.w; x++) {
            int k = (y0 + y) * f->camera.grid.w + x0 + x;
            double w = blending(f, part, add(part->origin, pt(x * GAP, y * GAP)));
            dest[k] = add(dest[k], mul(source[y * g.w + x], w));
            if (weights)
                weights[k] += w;
        }
}

static void copy_region(const Frame *f, const Frame *part, const Point *src, Point *dst) {
    Grid g = part->camera.grid;
    int x0 = (int)(part->origin.x - f->origin.x) / GAP, y0 = (int)(part->origin.y - f->origin.y) / GAP;

    for (int y = 0; y < g.h; y++)
        memcpy(dst + y * g.w, src + (y0 + y) * f->camera.grid.w + x0, (size_t)g.w * sizeof(Point));
}

// When a margin would land outside the work image, put the spare
// aperture on the opposite side. Origins stay on the 144-pixel lattice.
static int start_at(int size, int step, int core) {
    int space = imax(0, size - step - 2 * 1152);
    int last = ((space + 143) / 144) * 144;

    return imin(imax(0, core - 1152), last);
}

Rect fit_bounds(int w, int h, int sx, int sy, int x, int y) {
    int left = start_at(w, sx, x), top = start_at(h, sy, y);

    return (Rect){left, top, imin(w, left + sx + 2304), imin(h, top + sy + 2304)};
}

static Frame *fit_all(Frame *f, int *count, double *weights) {
    int sx = step_size(f->w), sy = step_size(f->h);

    if (f->panorama && !f->sparse && imax(f->w, f->h) < 11000 && area(f->w, f->h) <= 7200 * 7200) {
        sx = f->w;
        sy = f->h;
    }

    *count = ((f->w + sx - 1) / sx) * ((f->h + sy - 1) / sy);
    Frame *parts = temporary((size_t)*count, sizeof(Frame));
    Start *starts = temporary((size_t)*count, sizeof(Start));
    int n = 0;

    for (int y = 0; y < f->h; y += sy)
        for (int x = 0; x < f->w; x += sx) {
            double radius = len2(pt(x + .5 * (sx - f->w), y + .5 * (sy - f->h)));
            starts[n++] = (Start){x, y, f->panorama ? radius : -radius};
        }

    qsort(starts, (size_t)n, sizeof(Start), compare_start);

    for (int i = 0; i < n; i++) {
        if (atomic_load(&app.stop))
            reject("stopped");

        int x = starts[i].x, y = starts[i].y, right = imin(f->w, x + sx), bottom = imin(f->h, y + sy);
        Rect aperture = fit_bounds(f->w, f->h, sx, sy, x, y);
        Frame *part = parts + i;

        *part = *f;
        part->origin = add(f->origin, pt(aperture.left, aperture.top));
        part->w = aperture.right - aperture.left;
        part->h = aperture.bottom - aperture.top;
        part->core =
            (Bounds){f->origin.x + x, f->origin.y + y, f->origin.x + right, f->origin.y + bottom};
        part->camera.grid = new_grid(part->w / GAP + 2, part->h / GAP + 2, part->origin, GAP);
        // The coarse fit can use earlier controls in the overlap as a
        // geometric constraint. Each window must still find its own matches.
        log_line("%s window %d/%d", f->film->id, i + 1, n);
        fit_window(part, i == 0);
        if (!i) {
            f->camera.camera = part->camera.camera;
            f->camera.flip = part->camera.flip;
            if (n == 1) {
                f->origin = part->origin;
                f->extent = part->extent;
                f->camera.grid.origin = part->origin;
                f->camera.base = part->camera.base;
            }
        }

        if (f->camera.flip != part->camera.flip)
            reject("inconsistent camera orientation");

        for (int j = 0; j < part->controls.n; j++) {
            Point p = part->controls.a[j].p;
            Point displacement = f->sparse ? sample_grid(&part->camera.grid, p) : pt(0, 0);

            add_match(&f->controls, p, displacement);
        }

        discard(part->controls.a);
        part->controls = (Matches){0};
        combine(f, part, f->camera.grid.v, part->camera.grid.v, weights);
        discard(part->camera.grid.v);
        part->camera.grid.v = NULL;
        if (!part->detail.p && n > 8) {
            discard(part->reference.p);
            part->reference = (Image){0};
        }
    }

    for (size_t i = 0; i < area(f->camera.grid.w, f->camera.grid.h); i++) {
        if (weights[i] <= 0)
            reject("missing projection coverage");

        f->camera.grid.v[i] = mul(f->camera.grid.v[i], 1 / weights[i]);
    }

    check_shape(&f->camera.grid, true);

    return parts;
}

static void apply(Frame *f, Frame *parts, int count, const double *weights, const Point *input,
                  void (*correction)(Frame *, Point *)) {
    Grid *g = &f->camera.grid;
    size_t n = area(g->w, g->h);
    Point *delta = temporary(n, sizeof(Point));

    for (int j = 0; j < count; j++) {
        Frame *part = parts + j;
        Grid *grid = &part->camera.grid;
        size_t size = area(grid->w, grid->h);
        Point *local = temporary(size, sizeof(Point));

        grid->v = temporary(size, sizeof(Point));
        copy_region(f, part, g->v, grid->v);
        if (input)
            copy_region(f, part, input, local);

        correction(part, local);

        combine(f, part, delta, local, NULL);
        discard(grid->v);
        grid->v = NULL;
        discard(local);
    }

    for (size_t i = 0; i < n; i++)
        delta[i] = mul(delta[i], 1. / (weights[i] * 10));

    update_grid(g, delta);
    discard(delta);
}

static Grid keep_grid(Grid g) {
    if (g.v) {
        size_t n = area(g.w, g.h);
        Point *copy = allocate(n, sizeof(Point));

        memcpy(copy, g.v, n * sizeof(Point));
        g.v = copy;
    }

    return g;
}

typedef struct {
    Film *film;
    Map *map;
    GDALDatasetH images[MAX_SHEETS];
    struct FilmWindow *windows;
} Run;

static void solve(void *arg) {
    Run *run = arg;

    if (!prepare(run->film, &run->map->camera))
        reject("cannot open verified scan");

    Frame f = {.film = run->film, .camera = run->map->camera};

    // Keep the TIFF block cache alive across all reads of this film.
    for (int i = 0; i < f.camera.n; i++) {
        run->images[i] = GDALOpenShared(f.camera.sheet[i].path, GA_ReadOnly);
        if (!run->images[i])
            reject("cannot open film sheet");
    }

    Areas areas = {0};

    locate(&f, &areas);
    f.windows = &run->windows;
    f.camera.grid = new_grid(f.w / GAP + 2, f.h / GAP + 2, f.origin, GAP);
    double *weights = temporary(area(f.camera.grid.w, f.camera.grid.h), sizeof(double));
    int count = 0;
    Frame *parts = fit_all(&f, &count, weights);
    RoadData *lines = roads(&f);
    Point *streets = road_motion(&f, lines, false);

    apply(&f, parts, count, weights, streets, refine);
    discard(streets);
    if (f.panorama && f.camera.camera.v[1] != 0)
        apply(&f, parts, count, weights, NULL, refine_skew);

    // A second measurement of the native road ridge requires at least
    // one image sample per 1.5 m filter radius.
    if (parts[0].detail.p && fmax(f.scale.x, f.scale.y) <= ROAD_SIGMA) {
        Point *residuals = road_motion(&f, lines, true);

        apply(&f, parts, count, weights, residuals, refine_roads);
        discard(residuals);
    }

    discard(weights);

    for (int i = 0; i < count; i++) {
        // Verify the same continuous camera used to draw the map.
        parts[i].camera = f.camera;
        discard(parts[i].detail.p);
        parts[i].detail = (Image){0};
    }

    run->map->cells = areas.n;
    verify_map(&f, parts, count, areas, run->map, lines);
    run->map->camera = f.camera;
    run->map->camera.grid = keep_grid(f.camera.grid);
    run->map->camera.base = keep_grid(f.camera.base);
}

Map *realign(Film *film) {
    Map *map = allocate(1, sizeof *map);
    Run run = {.film = film, .map = map};
    bool ok = attempt(solve, &run);

    free_windows(run.windows);

    for (int i = 0; i < map->camera.n; i++)
        if (run.images[i])
            GDALClose(run.images[i]);

    if (!ok) {
        release_map(map);

        return NULL;
    }

    return map;
}
