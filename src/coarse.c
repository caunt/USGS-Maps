#include "vision.h"
#include <string.h>

typedef struct {
    int w, h, n, candidates;
    bool narrow;
    double coefficients[22];
    Image heights;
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

static Matches follow_strip(Sweep *s, Image a, Image b, int step, bool initial) {
    Matrix scale = resize_map(s->w, s->h, a.w, a.h), shrink = inverse(scale);
    Image aligned = image(a.w, a.h);

    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w; x++) {
            Point p = project(shrink, predict(s, project(scale, pt(x, y))));
            *at(aligned, x, y) = sample(b, nearbyint(p.x * 32) / 32, nearbyint(p.y * 32) / 32);
        }

    // Sample shorter exposures more densely to constrain both ends of the sweep.
    int spacing = s->narrow ? 10 : step == 2 ? 23 : step == 4 ? 13 : 10;
    Matches pairs = patches(a, aligned, spacing, .85 * 2 / 3);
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

    if (initial) {
        bool *mask = temporary((size_t)pairs.n, sizeof(bool));
        Matrix fit = identity();

        if (robust_fit(pairs, AFFINE, 2 * step, 5000, &fit, mask) < 15)
            reject("inconsistent image landmarks");

        Point mid = pt(.5 * s->w, .5 * s->h);
        Point shift = sub(project(fit, mid), mid);

        s->coefficients[0] = shift.x;
        s->coefficients[1] = shift.y;
        s->coefficients[2] = (fit.v[0] - 1) * mid.x;
        s->coefficients[3] = fit.v[3] * mid.x;
        s->coefficients[4] = fit.v[1] * mid.y;
        s->coefficients[5] = (fit.v[4] - 1) * mid.y;
    }

    if (step == 2) {
        Image z = s->heights;
        int n = z.w * z.h;
        double *heights = temporary((size_t)n, sizeof(double));

        for (int i = 0; i < n; i++)
            heights[i] = z.p[i];

        double middle = percentile(heights, n, .5);

        for (int i = 0; i < n; i++)
            z.p[i] = (float)((z.p[i] - middle) / 10);

        s->n = 11;
    }

    // Sample overlap controls at the same density as this level. They
    // regularize the fit without contributing to landmark counts.
    int every = (step / 2) * (step / 2);
    int regularizers = (s->overlap.n + every - 1) / every, total = pairs.n + regularizers;
    double *basis = temporary(area(total, s->n), sizeof(double)),
           *rhs = temporary(area(total, 2), sizeof(double));
    double *weight = temporary(total, sizeof(double));

    for (int i = 0; i < pairs.n; i++) {
        Match m = pairs.a[i];

        terms(s, m.p, basis + i * s->n);
        rhs[i * 2] = m.d.x - m.p.x;
        rhs[i * 2 + 1] = m.d.y - m.p.y;
    }

    for (int r = 0; r < regularizers; r++) {
        int i = pairs.n + r;
        Match m = s->overlap.a[r * every];

        terms(s, m.p, basis + i * s->n);
        rhs[2 * i] = m.d.x - m.p.x;
        rhs[2 * i + 1] = m.d.y - m.p.y;
        weight[i] = 1;
    }

    const double widths[] = {3, 1.5, 1, .75};

    for (int k = 0; k < 4; k++) {
        double width = step * widths[k];

        for (int i = 0; i < pairs.n; i++) {
            Point d = sub(predict(s, pairs.a[i].p), pairs.a[i].d);

            weight[i] = 1 / (1 + len2(d) / (width * width));
        }

        fit_linear(basis, rhs, weight, total, s->n, 2, s->coefficients);
    }

    double left = INFINITY, right = -INFINITY;
    int n = 0;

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
        Point a = project(c->camera, mul(add(top, center), .25)),
              b = project(c->camera, mul(add(bottom, center), .25));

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
    if (width > f->w && (f->sparse || fabs(gradient) * width / 4 > .198) &&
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

    Matrix original = c->camera;

    c->camera = compose(tilt, c->camera);
    Matrix back = inverse(c->camera);

    for (int i = 0; i < w * h; i++) {
        Point p = project(original, mul(add(observed[i], center), .25));

        observed[i] = sub(mul(project(back, p), 4), center);
    }
}

void coarse(Frame *f, Image film, Image target, bool first) {
    Camera *c = &f->camera;
    Grid g = c->grid;
    void *mark = checkpoint();
    Point *delta = temporary(area(g.w, g.h), sizeof(Point));
    Matches ties = {0};

    if (f->panorama) {
        Sweep s = {.w = f->w, .h = f->h, .n = 8, .narrow = f->narrow, .heights = elevation(f, GAP)};

        if (f->sparse && !first) {
            for (int i = 0; i < f->controls.n; i++) {
                Match m = f->controls.a[i];
                Point p = sub(m.p, f->origin);

                if (p.x >= 0 && p.x < f->w && p.y >= 0 && p.y < f->h)
                    add_match(&s.overlap, p, add(p, m.d));
            }
        }

        // Filter the same training pixels once for all four scales.
        Texture map_texture = filter_texture(target, true), film_texture = filter_texture(film, true);

        for (int step = 16; step >= 2; step /= 2) {
            void *band = checkpoint();
            Image a = texture_band(map_texture, step), b = texture_band(film_texture, step);

            ties = follow_strip(&s, a, b, step, step == 16);
            // If most patches disagreed, recenter at the fitted camera pose
            // before reducing the search radius.
            if (step == 16 && 2 * ties.n < s.candidates)
                ties = follow_strip(&s, a, b, step, false);

            if (step > 2)
                rewind_work(band);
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
            Image turned = render(f, 1, true);

            ties = local_pose(f, target, turned, &transform);
        }

        if (transform.v[0] <= 0)
            reject("inconsistent camera orientation");

        for (int y = 0; y < g.h; y++)
            for (int x = 0; x < g.w; x++)
                delta[y * g.w + x] = project(transform, pt(x * GAP, y * GAP));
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
