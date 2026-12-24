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

enum { LATTICE = 144, MARGIN = 1152, WINDOW = 7200, STEP = WINDOW - 2 * MARGIN };

static int ceiling(int n, int divisor) {
    return n / divisor + (n % divisor != 0);
}

typedef struct {
    int parts, step, last, inner;
} Division;

static Division divide(int size, bool whole) {
    int parts = whole || size <= WINDOW ? 1 : ceiling(size, STEP);
    int step = parts == 1 ? size : LATTICE * ceiling(size, parts * LATTICE);
    int last = LATTICE * ceiling(imax(0, size - step - 2 * MARGIN), LATTICE);

    return (Division){parts, step, last, ceiling(imax(0, last - step), STEP)};
}

FitSpan *fit_axis(int size, int across, bool whole, int *count) {
    Division a = divide(size, whole), b = divide(across, whole);
    // Move seams only when the frame needs fewer fits. Keep both edge
    // apertures and never squeeze a lone interior strip.
    bool rebalance = a.inner > 1 && (a.inner + 2 < a.parts || b.inner + 2 < b.parts);

    *count = rebalance ? a.inner + 2 : a.parts;
    FitSpan *spans = temporary(*count, sizeof *spans);
    int first = 0;

    for (int i = 0; i < *count; i++) {
        int past, start, end;

        if (rebalance) {
            int64_t units = (int64_t)((a.last - a.step) / LATTICE) * i / a.inner;

            past = i + 1 == *count ? size : a.step + MARGIN + (int)units * LATTICE;
            start = imax(0, first - MARGIN);
            end = imin(size, past + MARGIN);
        } else {
            past = imin(size, first + a.step);
            start = imin(imax(0, first - MARGIN), a.last);
            end = imin(size, start + a.step + 2 * MARGIN);
        }

        // Keep the same starting corner for camera orientation, even when
        // an outer region now owns more pixels than before.
        double offset = .5 * (a.step - size);

        if (*count > 1)
            offset += (double)a.step * (a.parts - 1) * i / (*count - 1);

        spans[i] = (FitSpan){start, end, first, past, offset};
        first = past;
    }

    return spans;
}

static double taper(double x) {
    return .5 + .5 * sin(clamp(x / MARGIN, -1, 1) * M_PI / 2);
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

static void fit_part(int i, void *data) {
    Frame *part = (Frame *)data + i;

    if (atomic_load(&app.stop))
        reject("stopped");

    fit_window(part, false);
}

// Guided windows read measurements from earlier overlapping neighbours.
// Windows on opposite sides of the calibrated region can run together.
int disjoint_windows(const Frame *parts, int count) {
    for (int i = 1; i < count; i++)
        for (int j = 0; j < i; j++) {
            Point d = sub(parts[i].origin, parts[j].origin);
            if (d.x < parts[j].w && d.x > -parts[i].w && d.y < parts[j].h && d.y > -parts[i].h)
                return i;
        }

    return count;
}

static Frame *fit_all(Frame *f, int *count, double *weights) {
    // Use one terrain model across all overlapping windows.
    if (f->panorama && !f->narrow) {
        Image heights = elevation(f, PATCH);

        f->rugged = uneven_terrain(heights, f->camera.theta);
        discard(heights.p);
    }

    bool whole =
        f->panorama && !f->guided && imax(f->w, f->h) < 11000 && area(f->w, f->h) <= WINDOW * WINDOW;
    int nx, ny;
    FitSpan *cols = fit_axis(f->w, f->h, whole, &nx), *rows = fit_axis(f->h, f->w, whole, &ny);

    *count = nx * ny;
    Frame *parts = temporary((size_t)*count, sizeof(Frame));
    Start *starts = temporary((size_t)*count, sizeof(Start));
    int n = 0;

    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            double radius = len2(pt(cols[x].offset, rows[y].offset));
            // A sparse strip can have a blank centre. Start the camera
            // fit at a measured section and follow its overlaps outward.
            if (f->guided) {
                Point middle =
                    pt(.5 * (cols[x].start + cols[x].end), .5 * (rows[y].start + rows[y].end));
                radius = len2(sub(add(f->origin, middle), f->anchor));
            }

            starts[n++] = (Start){x, y, f->panorama ? radius : -radius};
        }

    qsort(starts, (size_t)n, sizeof(Start), compare_start);

    for (int i = 0; i < n; i++) {
        if (atomic_load(&app.stop))
            reject("stopped");

        FitSpan x = cols[starts[i].x], y = rows[starts[i].y];
        Frame *part = parts + i;

        *part = *f;
        part->origin = add(f->origin, pt(x.start, y.start));
        part->w = x.end - x.start;
        part->h = y.end - y.start;
        part->core = (Bounds){f->origin.x + x.first, f->origin.y + y.first, f->origin.x + x.past,
                              f->origin.y + y.past};
        part->camera.grid = new_grid(part->w / GAP + 2, part->h / GAP + 2, part->origin, GAP);
    }

    log_line("%s fitting %d windows", f->film->id, n);
    int next = 0;

    if (n == 1) {
        fit_window(parts, true);
        f->origin = parts->origin;
        f->extent = parts->extent;
        f->camera.grid.origin = parts->origin;
        f->camera.base = parts->camera.base;
        next = 1;
    } else {
        start_window(parts, true);
    }

    f->camera.camera = parts->camera.camera;
    f->camera.flip = parts->camera.flip;

    for (int i = 0; i < n; i++) {
        Frame *part = parts + i;

        if (i == next) {
            int batch = imin(app.threads, n - i);

            next += f->guided ? disjoint_windows(part, batch) : batch;

            for (int j = imax(i, 1); j < next; j++) {
                parts[j].camera.camera = f->camera.camera;
                parts[j].camera.flip = f->camera.flip;
                if (f->guided)
                    parts[j].controls = f->controls;
            }

            parallel_for(next - i, fit_part, part);
        }

        f->refine_drift |= part->refine_drift;
        f->shadows |= part->shadows;
        if (f->camera.flip != part->camera.flip)
            reject("inconsistent camera orientation");

        for (int j = 0; j < part->controls.n; j++) {
            Point p = part->controls.a[j].p;
            Point displacement = f->guided ? sample_grid(&part->camera.grid, p) : pt(0, 0);

            add_match(&f->controls, p, displacement);
        }

        discard(part->controls.a);
        part->controls = (Matches){0};
        combine(f, part, f->camera.grid.v, part->camera.grid.v, weights);
        discard(part->camera.grid.v);
        part->camera.grid.v = NULL;
        // The independent checks always reload the 10 m reference if the
        // fit used a different sampling pitch.
        if (!part->detail.p && (n > 8 || part->reference.w != part->w)) {
            discard(part->reference.p);
            part->reference = (Image){0};
        }
    }

    discard(starts);
    discard(cols);
    discard(rows);

    for (size_t i = 0; i < area(f->camera.grid.w, f->camera.grid.h); i++) {
        if (weights[i] <= 0)
            reject("missing projection coverage");

        f->camera.grid.v[i] = mul(f->camera.grid.v[i], 1 / weights[i]);
    }

    fit_grid(&f->camera.grid, f->camera.grid.v);

    return parts;
}

typedef struct {
    Frame *f, *parts;
    const Point *input;
    Point **result;

    void (*correction)(Frame *, Point *);
} Adjust;

static void adjust(int j, void *arg) {
    Adjust *a = arg;
    Frame *part = a->parts + j;
    Grid *grid = &part->camera.grid;
    size_t size = area(grid->w, grid->h);
    Point *local = temporary(size, sizeof(Point));

    grid->v = temporary(size, sizeof(Point));
    copy_region(a->f, part, a->f->camera.grid.v, grid->v);
    if (a->input)
        copy_region(a->f, part, a->input, local);

    part->road_evidence = a->f->road_evidence;
    a->correction(part, local);
    discard(grid->v);
    grid->v = NULL;
    a->result[j] = local;
}

static Point *adjustment(Frame *f, Frame *parts, int count, const double *weights, const Point *input,
                         void (*correction)(Frame *, Point *)) {
    Grid *g = &f->camera.grid;
    size_t n = area(g->w, g->h);
    Point *delta = temporary(n, sizeof(Point));
    Point **results = temporary(count, sizeof(Point *));
    Adjust task = {f, parts, input, results, correction};

    parallel_for(count, adjust, &task);

    for (int j = 0; j < count; j++) {
        combine(f, parts + j, delta, results[j], NULL);
        discard(results[j]);
    }

    discard(results);

    for (size_t i = 0; i < n; i++)
        delta[i] = mul(delta[i], 1. / (weights[i] * 10));

    return delta;
}

static void apply(Frame *f, Frame *parts, int count, const double *weights, const Point *input,
                  void (*correction)(Frame *, Point *)) {
    Point *delta = adjustment(f, parts, count, weights, input, correction);

    update_grid(&f->camera.grid, delta);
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
} Run;

static void read_scale(int i, void *arg) {
    Frame *f = arg;
    Sheet *s = f->camera.sheet + i;
    int div = imax(1, (int)lrint(5. * s->h / (f->camera.span.y * 40)));
    int w = imax(1, (int)lrint((double)s->w / div)), h = imax(1, (int)lrint((double)s->h / div));

    if (area(w, h) <= 64000000 && imax(w, h) < 32767)
        f->sheets[i] = read_sheet(s, (Rect){0, 0, s->w, s->h}, w, h);
}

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
    // The source scale is common to every window. Workers only read it.
    f.sheets = temporary(f.camera.n, sizeof(Image));
    parallel_for(f.camera.n, read_scale, &f);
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

    // A tilted sweep also has an independent drift estimate from the
    // two training halves, even where fine contours disagree globally.
    bool fine = fmax(f.scale.x, f.scale.y) <= ROAD_SIGMA;
    bool optical = f.refine_drift || f.rugged || tilted_sweep(&f);

    // Even a short strip can have local drift after applying the road fit.
    // Coarse roads with an optical fit already take this step in refine_ridges.
    if (parts[0].detail.p && (fine || !optical))
        apply(&f, parts, count, weights, NULL, refine_exposure);

    if (parts[0].detail.p && (fine || optical)) {
        // If the native spacing exceeds the road filter radius, constrain
        // residual shifts with linear features visible in both images.
        Point *residuals = road_motion(&f, lines, true);

        apply(&f, parts, count, weights, residuals, fine ? refine_roads : refine_ridges);
        discard(residuals);
        if (!fine) {
            Point *image_motion = NULL;

            if (f.rugged && f.shadows)
                image_motion = adjustment(&f, parts, count, weights, NULL, final_exposure);

            constrain_lines(&f, lines, image_motion);
            discard(image_motion);
        }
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

    for (int i = 0; i < map->camera.n; i++)
        if (run.images[i])
            GDALClose(run.images[i]);

    if (!ok) {
        release_map(map);

        return NULL;
    }

    return map;
}
