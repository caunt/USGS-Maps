#include "vision.h"
#include <string.h>

typedef struct {
    int w, h, n, candidates;
    bool narrow, limit_curvature;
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

static Matches follow_strip(Sweep *s, Image a, Image b, int step, bool initial) {
    if (step == (s->height_scale > 0 ? 8 : 2)) {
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
    int n = 0;

    // The neighbours already hold the window where they overlap it.
    for (int i = 0; i < s->overlap.n; i++) {
        left = fmin(left, s->overlap.a[i].p.x);
        right = fmax(right, s->overlap.a[i].p.x);
    }

    for (int i = 0; i < pairs.n; i++) {
        Match m = pairs.a[i];

        if (length(sub(predict(s, m.p), m.d)) > imax(6, step * 2))
            continue;

        left = fmin(left, m.p.x);
        right = fmax(right, m.p.x);
        pairs.a[n++] = m;
    }

    if (n < 15 || right - left <= s->w * .4)
        reject("inconsistent strip landmarks");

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
    Image ground = visible_ground(f);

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

        // Centre the next search on the projection fitted in the overlap.
        // The new window still has to supply its own inliers at each scale.
        if (s.overlap.n)
            seed_pose(&s, s.overlap, 16);

        // Filter the same training pixels once for all four scales.
        Texture map_texture = filter_texture(target, true, f->guided),
                film_texture = filter_texture(film, true, f->guided);

        if (f->partial)
            hide_covered(f, film_texture);

        for (int step = 16; step >= 2; step /= 2) {
            void *band = checkpoint();
            Image a = texture_band(map_texture, step), b = texture_band(film_texture, step);

            Search level = {s, a, b, step, step == 16, {0}};

            // Where little ground is visible, a level without landmarks
            // leaves the window where its neighbours put it.
            if (s.overlap.n < 20)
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

        if (first)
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
