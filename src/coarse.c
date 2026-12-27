#include "vision.h"
#include <string.h>

typedef struct {
    int w, h, n, candidates, foreseen;
    bool narrow, limit_curvature, placed;
    double coefficients[22];
    Image heights;
    Point nadir;
    double height_scale;
    Matches overlap;
} Sweep;

static void terms(const Sweep *s, Point p, double *v) {
    double x = 2 * p.x / s->w - 1, y = 2 * p.y / s->h - 1;

    v[0] = 1;
    v[1] = x;
    v[2] = y;
    v[3] = x * x;
    v[4] = x * y;
    v[5] = y * y;
    v[6] = x * x * x;
    v[7] = x * x * y;
    if (s->n > 8) {
        double z = linear(s->heights, p.x / GAP, p.y / GAP);

        v[8] = z;
        v[9] = z * x;
        v[10] = z * y;
    }
}

static Point predict(const Sweep *s, Point p) {
    double values[11];

    terms(s, p, values);
    Point move = {0};

    for (int i = 0; i < s->n; i++) {
        move.x += s->coefficients[2 * i] * values[i];
        move.y += s->coefficients[2 * i + 1] * values[i];
    }

    return add(p, move);
}

static bool seed_pose(Sweep *s, Matches pairs, int step) {
    if (pairs.n < 20)
        return false;

    bool *mask = temporary((size_t)pairs.n, sizeof(bool));
    Matrix fit = identity();

    if (robust_fit(pairs, AFFINE, 2 * step, 5000, &fit, mask) < 15)
        return false;

    Point mid = pt(.5 * s->w, .5 * s->h);
    Point shift = sub(project(fit, mid), mid);

    s->coefficients[0] = shift.x;
    s->coefficients[1] = shift.y;
    s->coefficients[2] = (fit.v[0] - 1) * mid.x;
    s->coefficients[3] = fit.v[3] * mid.x;
    s->coefficients[4] = fit.v[1] * mid.y;
    s->coefficients[5] = (fit.v[4] - 1) * mid.y;

    return true;
}

static void add_terrain(Sweep *s) {
    Image z = s->heights;
    int n = z.w * z.h;
    double *heights = temporary((size_t)n, sizeof(double));

    for (int i = 0; i < n; i++)
        heights[i] = z.p[i];

    double middle = percentile(heights, n, .5);

    for (int i = 0; i < n; i++)
        z.p[i] = (float)((z.p[i] - middle) / 10);

    s->n = 11;
    // A ray at horizontal distance r from nadir moves r*dz/H on
    // the image plane. Seed the terrain solve with that displacement.
    s->coefficients[16] = (s->w * .5 - s->nadir.x) * s->height_scale;
    s->coefficients[17] = (s->h * .5 - s->nadir.y) * s->height_scale;
    s->coefficients[18] = s->w * .5 * s->height_scale;
    s->coefficients[21] = s->h * .5 * s->height_scale;
}

// Any place collects some matches by accident, in proportion to the area of
// the tolerance.
static double accidental(int step, int radius) {
    double reach = fmax(6, step * 2) / step, side = 2 * radius + 1;

    return M_PI * reach * reach / (side * side);
}

static bool agrees(const Sweep *s, Match m, int step) {
    return length(sub(predict(s, m.p), m.d)) <= imax(6, step * 2);
}

// Move the landmarks that the sweep predicts to the front, and count them.
static int agreeing(const Sweep *s, Matches pairs, int step) {
    int n = 0;

    for (int i = 0; i < pairs.n; i++) {
        Match m = pairs.a[i];

        if (!agrees(s, m, step))
            continue;

        pairs.a[i] = pairs.a[n];
        pairs.a[n++] = m;
    }

    return n;
}

static Matches follow_strip(Sweep *s, Image a, Image b, int step, bool initial) {
    if (s->n == 8 && step == (s->height_scale > 0 ? 8 : 2))
        add_terrain(s);

    Sweep before = *s;
    Matrix scale = resize_map(s->w, s->h, a.w, a.h), shrink = inverse(scale);
    Image aligned = image(a.w, a.h);

    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w; x++) {
            Point p = project(shrink, predict(s, project(scale, pt(x, y))));
            *at(aligned, x, y) = sample(b, nearbyint(p.x * 32) / 32, nearbyint(p.y * 32) / 32);
        }

    // Sample shorter exposures more densely to constrain both ends of the sweep.
    int spacing = s->narrow ? 10 : step == 2 ? 23 : step == 4 ? 13 : 10;
    // When the first camera estimate has minority support, search farther
    // around its prediction before moving to the finer octave.
    int radius = 16;

    if (step == 16 && !initial)
        radius = imax(radius, imin(2 * radius, (imin(a.w, a.h) - 40) / 2 - spacing));

    Matches pairs = patches(a, aligned, spacing, .85 * 2 / 3, radius);
    int used = 0;

    for (int i = 0; i < pairs.n; i++) {
        Point p = project(scale, pairs.a[i].p), q = predict(s, project(scale, pairs.a[i].d));

        if (!reserved((int)floor((p.x + .5) / 24), (int)floor((p.y + .5) / 24))) {
            pairs.a[used++] = (Match){p, q};
        }
    }

    pairs.n = used;
    if (pairs.n < 20)
        reject("too few independent strip landmarks");

    s->foreseen = 0;

    for (int i = 0; i < pairs.n; i++)
        s->foreseen += agrees(s, pairs.a[i], step);

    if (initial && !seed_pose(s, pairs, step))
        reject("inconsistent image landmarks");

    // Sample overlap controls at the same density as this level. They
    // regularize the fit without contributing to landmark counts.
    int every = (step / 2) * (step / 2);
    int regularizers = (s->overlap.n + every - 1) / every, total = pairs.n + regularizers;
    int bend = s->limit_curvature ? 5 : 0;

    total += bend;
    bool rays = s->height_scale > 0 && s->n > 8;
    // The cross-track angle comes from the sweep. Along-track tilt is
    // unknown, so leave its constant height coefficient free.
    int horizontal = rays ? 8 : s->n, vertical = rays ? 9 : s->n;
    double *across = temporary(area(total, horizontal), sizeof(double));
    double *along = temporary(area(total, vertical), sizeof(double));
    double *x = temporary(total, sizeof(double)), *y = temporary(total, sizeof(double));
    double *weight = temporary(total, sizeof(double));

    for (int i = 0; i < pairs.n + regularizers; i++) {
        Match m = i < pairs.n ? pairs.a[i] : s->overlap.a[(i - pairs.n) * every];
        double basis[11];

        terms(s, m.p, basis);
        memcpy(across + i * horizontal, basis, horizontal * sizeof(double));
        memcpy(along + i * vertical, basis, vertical * sizeof(double));
        x[i] = m.d.x - m.p.x;
        y[i] = m.d.y - m.p.y;
        if (rays) {
            x[i] -= basis[8] * s->coefficients[16] + basis[9] * s->coefficients[18];
            y[i] -= basis[10] * s->coefficients[21];
        }

        weight[i] = 1;
    }

    // Average squared curvature of the polynomial on [-1,1]^2. Penalize
    // bending more on the coarse levels and leave translation and tilt free.
    const double curvature[] = {4, 2, 4, 12, 4};

    for (int j = 0; j < bend; j++) {
        int i = pairs.n + regularizers + j;

        across[i * horizontal + 3 + j] = 1;
        along[i * vertical + 3 + j] = 1;
        weight[i] = sqrt(curvature[j]) * step / 32.;
    }

    const double widths[] = {3, 1.5, 1, .75};

    for (int k = 0; k < 4; k++) {
        double width = step * widths[k];

        for (int i = 0; i < pairs.n; i++) {
            Point d = sub(predict(s, pairs.a[i].p), pairs.a[i].d);

            weight[i] = 1 / (1 + len2(d) / (width * width));
        }

        double x_fit[11], y_fit[11];

        fit_linear(across, x, weight, total, horizontal, 1, x_fit);
        fit_linear(along, y, weight, total, vertical, 1, y_fit);

        for (int i = 0; i < horizontal; i++)
            s->coefficients[2 * i] = x_fit[i];

        for (int i = 0; i < vertical; i++)
            s->coefficients[2 * i + 1] = y_fit[i];
    }

    double left = INFINITY, right = -INFINITY;
    int n = agreeing(s, pairs, step);

    // The neighbours already hold the window where they overlap it.
    for (int i = 0; i < s->overlap.n; i++) {
        left = fmin(left, s->overlap.a[i].p.x);
        right = fmax(right, s->overlap.a[i].p.x);
    }

    for (int i = 0; i < n; i++) {
        left = fmin(left, pairs.a[i].p.x);
        right = fmax(right, pairs.a[i].p.x);
    }

    bool confirmed = right - left > s->w * .4;

    // Landmarks on a small part of a window cannot bend the rest of it. They
    // can still confirm the place that the strip gave it, if most of them
    // agree with it as it is.
    if (!confirmed && s->placed) {
        *s = before;
        n = agreeing(s, pairs, step);
        confirmed = 2 * n > pairs.n;
    }

    if (n < 15 || !confirmed)
        reject("inconsistent strip landmarks");

    // The strip knows the place better than matches by accident.
    if (s->placed && n < 3 * pairs.n * accidental(step, radius))
        reject("accidental strip landmarks");

    log_line("Strip landmarks %d of %d", n, pairs.n);
    s->candidates = pairs.n;
    pairs.n = n;

    return pairs;
}

typedef struct {
    Sweep sweep;
    Image map, film;
    int step;
    bool initial;
    Matches ties;
} Search;

static void search(void *arg) {
    Search *r = arg;

    r->ties = follow_strip(&r->sweep, r->map, r->film, r->step, r->initial);
}

// Cloud, water and blank film have no texture to follow. Where they cover
// most of a window they would outvote the ground.
static void hide_covered(const Frame *f, Texture film) {
    Image ground = visible_ground(f, NULL);

    for (int y = 0; y < film.mask.h; y++)
        for (int x = 0; x < film.mask.w; x++)
            if (*at(ground, imin(x / PATCH, ground.w - 1), imin(y / PATCH, ground.h - 1)) <= 0)
                *at(film.detail, x, y) = *at(film.mask, x, y) = 0;

    discard(ground.p);
}

void calibrate_sweep(Frame *f, Point *observed) {
    Camera *c = &f->camera;
    int w = c->grid.w, h = c->grid.h;
    Point center = add(f->origin, pt(.5, .5));
    double *drift = temporary((size_t)w, sizeof(double));
    double max_slope = 0, sx = 0, sy = 0, xx = 0, xy = 0;
    Point principal = mul(c->span, .5);

    for (int i = 0; i < w; i++) {
        Point top = observed[i], bottom = observed[(h - 1) * w + i];

        max_slope = fmax(max_slope, fabs(bottom.x - top.x) / ((h - 1) * GAP));
        Point a = into_view(c, mul(add(top, center), .25)),
              b = into_view(c, mul(add(bottom, center), .25));

        drift[i] = (b.x - a.x) / (b.y - a.y);
        // Intersect each measured column with the central sensor row.
        double column = a.x - (a.y - principal.y) * drift[i] - principal.x;

        sx += column;
        sy += drift[i];
        xx += column * column;
        xy += column * drift[i];
    }

    double spread = xx - sx * sx / w;
    double gradient = spread > 0 ? (xy - sx * sy / w) / spread : 0;
    double width = f->extent.right - f->extent.left;
    Matrix tilt;

    // On a long strip the columns can lean in opposite directions at the
    // two ends. Fit one perspective transform before estimating local motion.
    bool weak = f->guided || (f->rugged && f->shadows);

    if (width > f->w && (weak || fabs(gradient) * width / 4 > .198) &&
        fabs(gradient) * c->span.y < .198) {
        double slope = (sy - gradient * sx) / w;
        Matrix t = {{1, 0, principal.x, 0, 1, principal.y, 0, 0, 1}};
        Matrix lens = {{1, slope, 0, 0, 1, 0, 0, -gradient, 1}};

        tilt = compose(t, compose(lens, inverse(t)));
    } else {
        if (max_slope <= .198)
            return;

        double slope = percentile(drift, w, .5);

        tilt = (Matrix){{1, slope, -slope * c->span.y * .5, 0, 1, 0, 0, 0, 1}};
    }

    Camera original = *c;

    c->camera = compose(tilt, c->camera);

    for (int i = 0; i < w * h; i++) {
        Point p = into_view(&original, mul(add(observed[i], center), .25));

        observed[i] = sub(mul(out_of_view(c, p), 4), center);
    }
}

// The last camera pass resolves 20 m. Model relief from the first
// refinement if local height variation moves features by more than a
// sample at the edge of the sweep. Broad slopes are part of the planar fit.
bool uneven_terrain(Image heights, double steepest) {
    void *mark = checkpoint();
    Image mean = image(heights.w, heights.h);

    gaussian(heights, mean, 6., 0, false);
    double sum = 0;
    size_t n = count_pixels(heights);

    for (size_t i = 0; i < n; i++) {
        double dz = heights.p[i] - mean.p[i];

        sum += dz * dz;
    }

    rewind_work(mark);

    return sqrt(sum / (double)n) * steepest > 20.;
}

// The first window can still turn a camera that was not aimed. It stays
// above the middle of its view.
static void known_rays(Sweep *s, const Frame *f) {
    const Camera *c = &f->camera;
    Point nadir = f->aimed ? c->nadir : project(inverse(c->camera), mul(c->span, .5));

    s->nadir = sub(mul(nadir, 4), f->origin);
    s->height_scale = f->parallax / 4;
}

// Fit the direction of the camera, its flight during the sweep and the row
// that sweeps straight to points on the map and on the film, each with its
// trust. The larger the empty share of the strip, the more of this do the
// points leave open, and the more it is held to what is known.
void fit_view(Frame *f, const Match *points, const double *trust, int n, double empty) {
    enum { TILT = 6, DRIFT = 8, ROW = 10, UNKNOWN = 11, PASSES = 16, KNOWN = 5 };

    Camera *c = &f->camera;
    double unit = c->span.x / 2, tall = c->span.y / unit * cos(.7 * c->theta);
    double wide = tan(c->theta),
           steep = 2 * c->theta * (c->bounds[3] - c->bounds[1]) / (c->bounds[2] - c->bounds[0]) / tall;
    Matrix local = {{1 / unit, 0, -1, 0, 1 / unit, -c->span.y / 2 / unit, 0, 0, 1}};
    double *terms = temporary(area(2 * n + KNOWN, UNKNOWN), sizeof(double));
    double *rhs = temporary((size_t)(2 * n + KNOWN), sizeof(double)),
           *weight = temporary((size_t)(2 * n + KNOWN), sizeof(double));
    double *error = temporary((size_t)n, sizeof(double)), *order = temporary((size_t)n, sizeof(double));
    Point tilt = f->tilt;
    // Points are off by about 40 m, and all within one height of the strip
    // are off together.
    double hold = sqrt(empty * n * c->span.y / c->span.x) / unit;
    double flight = c->span.y / 4 / unit, degree = M_PI / 180;

    for (int pass = 0; pass < PASSES; pass++) {
        Matrix back = compose(local, compose(inverse(c->camera), inverse(local)));
        double base = back.v[8];

        for (int i = 0; i < 9; i++)
            back.v[i] /= base;

        for (int i = 0; i < n; i++)
            order[i] = error[i] = length(sub(out_of_view(c, film_view(c, points[i].d)), points[i].p));

        // Large errors lose their weight once the view explains the rest.
        double width = pass < PASSES / 2 ? INFINITY : fmax(1, 3 * percentile(order, n, .5));

        for (int i = 0; i < n; i++) {
            Point seen = film_view(c, points[i].d), view = project(local, seen);
            double angle = view_angle(c, seen);
            // Take the flight so far out on the round earth, then let the
            // plane and the flight explain the rest together.
            Point flown = mul(c->drift, angle);
            Point map = project(local, add(level_ground(c, sub(points[i].p, flown)), flown));
            double depth = back.v[6] * view.x + back.v[7] * view.y + 1;

            for (int axis = 0; axis < 2; axis++) {
                double *row = terms + (size_t)(2 * i + axis) * UNKNOWN, value = axis ? map.y : map.x;

                memset(row, 0, UNKNOWN * sizeof(double));
                row[3 * axis] = view.x / depth;
                row[3 * axis + 1] = view.y / depth;
                row[3 * axis + 2] = 1 / depth;
                row[6] = -value * view.x / depth;
                row[7] = -value * view.y / depth;
                row[DRIFT + axis] = angle;
                row[ROW] = -(back.v[3 * axis + 1] - value * back.v[7]) * tall / cos(angle) / depth;
                rhs[2 * i + axis] = value / depth;
                weight[2 * i + axis] = trust[i] / (1 + error[i] * error[i] / (width * width));
            }
        }

        // A camera flies on by about the height of its strip while it turns
        // around once, and the straight row lies on the film. The footprint
        // gives the direction within .7 degrees, and without a usable one the
        // first fit gives it.
        const struct {
            int term;
            double value, loose;
        } known[KNOWN] = {
            {DRIFT, 0, flight},
            {DRIFT + 1, 0, flight},
            {ROW, -c->row, .5},
            {TILT, f->tilt.x * wide, (1 + f->tilt.x * f->tilt.x) * degree * wide},
            {TILT + 1, f->tilt.y * steep, (1 + f->tilt.y * f->tilt.y) * degree * steep},
        };

        int rows = 2 * n + (f->held ? KNOWN : KNOWN - 2);

        for (int i = 2 * n; i < rows; i++) {
            double *row = terms + (size_t)i * UNKNOWN;

            memset(row, 0, UNKNOWN * sizeof(double));
            row[known[i - 2 * n].term] = 1;
            rhs[i] = known[i - 2 * n].value;
            weight[i] = hold / known[i - 2 * n].loose;
        }

        double fit[UNKNOWN];

        fit_linear(terms, rhs, weight, rows, UNKNOWN, 1, fit);
        memcpy(back.v, fit, DRIFT * sizeof(double));
        back.v[8] = 1;
        c->camera = compose(inverse(local), compose(inverse(back), local));
        c->drift = mul(pt(fit[DRIFT], fit[DRIFT + 1]), unit);
        c->row += fit[ROW];
        tilt = locate_nadir(f);
    }

    if (!f->held)
        f->tilt = tilt;

    f->held = true;
}

// How far the landmarks around a column of the strip hold its curve, from 0 to
// 1. Beyond them the polynomial runs off by kilometres. It counts in full
// where there are as many as a window needs. The rate is that of accidental
// landmarks for every pixel along the strip.
double curve_support(Matches ties, double rate, double x, double reach) {
    double around = -3 * rate * 2 * reach;

    for (int i = 0; i < ties.n; i++)
        around += fabs(ties.a[i].p.x - x) <= reach;

    return clamp(around / 30, 0, 1);
}

// The sections place the strip roughly, and the footprint gives only a
// first guess of the direction. Follow the whole strip on reduced images
// and fit the view to its matches. What the view cannot explain is left as
// a start for every window. Return its typical size in metres.
double refine_strip(Frame *f, const Image map[3], const Image photo[3]) {
    Camera *c = &f->camera;
    void *mark = checkpoint();
    Sweep s = {.w = f->w, .h = f->h, .n = 8, .heights = elevation(f, GAP)};
    Matches ties = {0};
    const Point half = pt(.5, .5);

    known_rays(&s, f);

    for (int i = 0; i < 3; i++)
        ties = follow_strip(&s, map[i], photo[i], 16 >> i, !i);

    Sweep level = s;
    Matches points = {0}, rest = {0};
    int step = 1 + ties.n / 4000;

    // Relief moves a point in the view and does not turn the camera.
    level.n = 8;

    for (int i = 0; i < ties.n; i += step) {
        Match m = ties.a[i];
        Point q = add(m.d, sub(predict(&level, m.p), predict(&s, m.p)));

        add_match(&points, mul(add(add(m.p, f->origin), half), .25), scan_point(c, add(q, f->origin)));
    }

    Camera before = *c;
    double *support = temporary((size_t)f->w, sizeof(double)), power = 0;
    double *trust = temporary((size_t)points.n, sizeof(double));
    double rate = accidental(4, 16) * s.candidates / f->w;

    for (int x = 0; x < f->w; x += 8 * PATCH)
        support[x] = curve_support(ties, rate, x, c->span.y * 2);

    for (int i = 0; i < points.n; i++)
        trust[i] = support[(int)ties.a[i * step].p.x / (8 * PATCH) * (8 * PATCH)];

    double covered = 0, columns = 0;

    for (int x = 0; x < f->w; x += 8 * PATCH)
        if (x + f->origin.x >= 0 && x + f->origin.x < 4 * c->span.x) {
            covered += support[x];
            columns++;
        }

    if (!(covered > 0))
        reject("inconsistent strip landmarks");

    fit_view(f, points.a, trust, points.n, 1 - covered / columns);

    for (int y = 0; y < f->h; y += 8 * PATCH)
        for (int x = 0; x < f->w; x += 8 * PATCH) {
            Point p = pt(x, y), q = add(predict(&level, p), f->origin), film = scan_point(&before, q);

            if (support[x] < 1) {
                Point seen = scan_point(c, add(p, f->origin));

                film = support[x] > 0 ? add(seen, mul(sub(film, seen), support[x])) : seen;
            }

            if (film.x < c->bounds[0] || film.x > c->bounds[2] || film.y < c->bounds[1] ||
                film.y > c->bounds[3])
                continue;

            p = add(p, f->origin);
            q = sub(mul(out_of_view(c, film_view(c, film)), 4), half);
            // The new view puts the film point at q, but it belongs to p.
            add_match(&rest, p, sub(q, p));
            power += len2(sub(q, p));
        }

    if (!rest.n)
        reject("inconsistent strip landmarks");

    double left = 10 * sqrt(power / rest.n), side = view_angle(c, into_view(c, c->nadir));

    log_line(
        "%s strip follows %d of %d landmarks, looks %.1f degrees from the nadir and bends by %.0f m",
        f->film->id, ties.n, s.candidates, fabs(side) * 180 / M_PI, left);
    f->strip = rest;
    rewind_keeping(mark, rest.a);

    return left;
}

// Does the ground at a place look like the film? A fit bends towards matches
// by accident, so count the landmarks of the finest picture that agree with
// the fit of the coarser ones, before they take part in it. None of 207
// places on wrong ground had more than 5.3 %, 46 of 47 right ones at least 13 %.
void confirm_place(const Frame *f, const Image map[3], const Image photo[3]) {
    Sweep s = {.w = f->w, .h = f->h, .n = 8};

    for (int i = 0; i < 3; i++)
        follow_strip(&s, map[i], photo[i], 16 >> i, !i);

    if (s.foreseen < imax(30, s.candidates / 10))
        reject("accidental strip landmarks");
}

void coarse(Frame *f, Image film, Image target, bool first) {
    Camera *c = &f->camera;
    Grid g = c->grid;
    void *mark = checkpoint();
    Point *delta = temporary(area(g.w, g.h), sizeof(Point));
    Matches ties = {0};

    if (f->panorama) {
        Sweep s = {.w = f->w, .h = f->h, .n = 8, .narrow = f->narrow, .heights = elevation(f, GAP)};

        // Sparse observations leave curvature outside the measured part
        // weakly constrained even on level ground.
        s.limit_curvature = f->guided || (f->rugged && f->shadows);
        if (f->rugged || f->aimed)
            known_rays(&s, f);

        if (f->guided && !first) {
            for (int i = 0; i < f->controls.n; i++) {
                Match m = f->controls.a[i];
                Point p = sub(m.p, f->origin);

                if (p.x >= 0 && p.x < f->w && p.y >= 0 && p.y < f->h)
                    add_match(&s.overlap, p, add(p, m.d));
            }
        }

        Matches start = {0};

        for (int i = 0; i < f->strip.n; i++) {
            Match m = f->strip.a[i];
            Point p = sub(m.p, f->origin);

            if (p.x >= 0 && p.x < f->w && p.y >= 0 && p.y < f->h)
                add_match(&start, p, add(p, m.d));
        }

        // The rays belong to the position, even if no search succeeds.
        s.placed = start.n > 0 && seed_pose(&s, start, 16);
        if (s.placed)
            add_terrain(&s);

        // Centre the next search on the projection fitted in the overlap.
        // The new window still has to supply its own inliers at each scale.
        if (s.overlap.n && !s.placed)
            seed_pose(&s, s.overlap, 16);

        // Filter the same training pixels once for all four scales.
        Texture map_texture = filter_texture(target, PATCH, f->guided),
                film_texture = filter_texture(film, PATCH, f->guided);

        if (f->partial)
            hide_covered(f, film_texture);

        // The strip already places the window within a few samples. A wide
        // search could only lose it again where little ground is visible.
        int widest = s.placed ? 8 : 16;

        for (int step = widest; step >= 2; step /= 2) {
            void *band = checkpoint();
            Image a = texture_band(map_texture, step), b = texture_band(film_texture, step);

            Search level = {s, a, b, step, step == widest, {0}};

            // Where little ground is visible, a level without landmarks
            // leaves the window where its neighbours put it.
            if (s.overlap.n < 20 && !s.placed)
                search(&level);
            else if (!survive(search, &level)) {
                level.sweep = s;
                level.ties = ties;
            }

            s = level.sweep;
            ties = level.ties;
            // If most patches disagreed, recenter at the fitted camera pose
            // before reducing the search radius. Where little ground is
            // visible the wider search can lose the pose. Keep the first one
            // unless more patches agree.
            if (step == 16 && 2 * ties.n < s.candidates) {
                Search wide = {s, a, b, step, false, {0}};

                if (survive(search, &wide) && wide.ties.n > ties.n) {
                    s = wide.sweep;
                    ties = wide.ties;
                }
            }

            rewind_keeping(band, ties.a);
        }

        for (int y = 0; y < g.h; y++)
            for (int x = 0; x < g.w; x++)
                delta[y * g.w + x] = predict(&s, pt(x * GAP, y * GAP));

        // One window cannot improve a view that fits the whole strip.
        if (first && !f->strip.n)
            calibrate_sweep(f, delta);
    } else {
        Matrix transform = identity();

        ties = local_pose(f, target, film, &transform);
        if (transform.v[0] < 0) {
            if (!first)
                reject("inconsistent camera orientation");

            c->flip = !c->flip;
            Image turned = film.p ? render(f, 1, true) : (Image){0};

            ties = local_pose(f, target, turned, &transform);
        }

        if (transform.v[0] <= 0)
            reject("inconsistent camera orientation");

        for (int y = 0; y < g.h; y++)
            for (int x = 0; x < g.w; x++)
                delta[y * g.w + x] = project(transform, pt(x * GAP, y * GAP));

        // A single plane cannot capture curvature across a wide view.
        // Retain the spatially consistent part of the measured residuals.
        if (training_step(f) == 2 && ties.n >= 30) {
            for (int i = 0; i < ties.n; i++) {
                Match *m = ties.a + i;

                m->d = sub(m->d, project(transform, m->p));
            }

            Point *residual = smooth_motion(&ties, &g, 85. * 2.);

            for (int i = 0; i < g.w * g.h; i++)
                delta[i] = add(delta[i], residual[i]);
        }
    }

    for (int y = 0; y < g.h; y++)
        for (int x = 0; x < g.w; x++)
            delta[y * g.w + x] = sub(delta[y * g.w + x], pt(x * GAP, y * GAP));

    update_grid(&g, delta);

    // Keep the control positions for rejecting close-by validation points.
    for (int i = 0; i < ties.n; i++)
        ties.a[i].p = add(ties.a[i].p, f->origin);

    f->controls = ties;
    rewind_keeping(mark, ties.a);
}
