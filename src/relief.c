#include "vision.h"
#include <stdlib.h>

// A steep, dark slope can leave the 10 m search range even after fitting
// the sweep. Require neighbouring patches to confirm its motion. The
// candidate itself contributes no weight to its own correction. A few
// scattered patches do not carry the empty ground around them along: less
// than eight confirmed ones nearby move it by their share only.
void terrain_motion(Grid *grid, Matches patches_here, int step) {
    if (patches_here.n < 30)
        return;

    void *mark = checkpoint();
    Point *locations = temporary(patches_here.n, sizeof(Point));

    for (int i = 0; i < patches_here.n; i++)
        locations[i] = patches_here.a[i].p;

    Tree *tree = tree_build(locations, patches_here.n);
    Matches consistent = {0};
    Image support = image(grid->w, grid->h);
    bool displaced = false;

    for (int i = 0; i < patches_here.n; i++) {
        Match m = patches_here.a[i];
        Neighbour neighbours[NEAREST_CONTROLS];
        int count = nearest(tree, m.p, NEAREST_CONTROLS, neighbours);
        Point total = {0};
        double mass = 0, weight = 0;

        for (int j = 0; j < count; j++) {
            if (neighbours[j].i == i)
                continue;

            Point d = patches_here.a[neighbours[j].i].d;
            // Distance in search radii, displacement in two-pixel tolerances.
            double r = neighbours[j].distance / (36. * step);
            double w = exp(-.5 * r * r), error = len2(sub(m.d, d)) / 4.;

            mass += w;
            w /= 1. + error * error;
            total = add(total, mul(d, w));
            weight += w;
        }

        if (weight < 4 || weight * 5 < mass)
            continue;

        Point move = mul(total, 1. / weight);

        displaced |= len2(move) > 4.;
        add_match(&consistent, m.p, move);
        // Nothing at the limits above, and full weight at three times them.
        *at(support, (int)clamp(round(m.p.x / grid->gap), 0, grid->w - 1),
            (int)clamp(round(m.p.y / grid->gap), 0, grid->h - 1)) +=
            (float)(clamp((weight / 4 - 1) / 2, 0, 1) * clamp((weight * 5 / mass - 1) / 2, 0, 1));
    }

    if (consistent.n >= 30 && displaced) {
        double radius = 40. * step, sigma = radius / grid->gap;
        Point *motion = smooth_motion(&consistent, grid, radius);

        gaussian(support, support, sigma, 0, true);

        for (int i = 0; i < grid->w * grid->h; i++) {
            double power = len2(motion[i]);
            double share = clamp(support.p[i] * 2 * M_PI * sigma * sigma / 8, 0, 1);

            motion[i] = mul(motion[i], share * step * power / (power + 4.));
        }

        update_grid(grid, motion);
    }

    rewind_work(mark);
}

// Cubic spline interpolation of each independent correlation surface.
static void spline_line(double *a, int stride) {
    double upper[SIDE], b[SIDE];

    upper[0] = .5;
    b[0] = 1.5 * a[0];

    for (int i = 1; i < SIDE; i++) {
        double left = i == SIDE - 1 ? 2 : 1;
        double k = 1 / (4 - left * upper[i - 1]);

        upper[i] = k;
        b[i] = (6 * a[i * stride] - left * b[i - 1]) * k;
    }

    a[(SIDE - 1) * stride] = b[SIDE - 1];

    for (int i = SIDE - 2; i >= 0; i--)
        a[i * stride] = b[i] - upper[i] * a[(i + 1) * stride];
}

static void kernel(double x, double w[4], double d[4]) {
    double y = 1 - x;

    w[0] = y * y * y / 6;
    w[1] = (4 + x * x * (3 * x - 6)) / 6;
    w[2] = (4 + y * y * (3 * y - 6)) / 6;
    w[3] = x * x * x / 6;
    d[0] = -.5 * y * y;
    d[1] = 1.5 * x * x - 2 * x;
    d[2] = 2 * y - 1.5 * y * y;
    d[3] = .5 * x * x;
}

static double spline_value(const double *s, double x, double y, Point *grad) {
    *grad = pt(0, 0);
    if (!(x >= 0 && y >= 0 && x <= 20 && y <= 20))
        return 0;

    int u = (int)x, v = (int)y;
    double a[4], b[4], da[4], db[4], val = 0;

    kernel(x - u, a, da);
    kernel(y - v, b, db);

    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) {
            int col = abs(u + i - 1), row = abs(v + j - 1);
            if (col > 20)
                col = 40 - col;

            if (row > 20)
                row = 40 - row;

            double c = s[row * SIDE + col];
            val += c * a[i] * b[j];
            grad->x += c * da[i] * b[j];
            grad->y += c * a[i] * db[j];
        }

    return val;
}

// Read a score surface between its shifts: the inner half at half the step.
void halve_shifts(const float *scores, float *out) {
    double values[BINS];

    for (int i = 0; i < BINS; i++)
        values[i] = scores[i];

    for (int i = 0; i < SIDE; i++)
        spline_line(values + i, SIDE);

    for (int i = 0; i < SIDE; i++)
        spline_line(values + i * SIDE, 1);

    for (int i = 0; i < BINS; i++) {
        Point gradient;

        out[i] = (float)spline_value(values, 5 + .5 * (i % SIDE), 5 + .5 * (i / SIDE), &gradient);
    }
}

typedef struct {
    Match *terms;
    int count;
    double precision[4];
    double *coefficients;
} Surface;

static double objective(Surface s, const double *p, double *grad) {
    double total = 0;

    for (int i = 0; i < 4; i++) {
        grad[i] = s.precision[i] * p[i];
        total += .5 * p[i] * grad[i];
    }

    for (int i = 0; i < s.count; i++) {
        Point q = s.terms[i].d, b = s.terms[i].p, g;
        double x = q.x + b.x * p[0] + b.y * p[2], y = q.y + b.x * p[1] + b.y * p[3];

        total -= spline_value(s.coefficients + (size_t)i * BINS, x + 10, y + 10, &g);
        grad[0] -= g.x * b.x;
        grad[1] -= g.y * b.x;
        grad[2] -= g.x * b.y;
        grad[3] -= g.y * b.y;
    }

    return total;
}

static double dot4(const double *a, const double *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

static void optimize(Surface s, double p[4]) {
    double h[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    double g[4];
    double loss = objective(s, p, g);

    for (int pass = 0; pass < 64 && dot4(g, g) > 1e-6; pass++) {
        double step[4], next[4], grad[4], change[4];

        for (int i = 0; i < 4; i++)
            step[i] = -dot4(h[i], g);

        double slope = dot4(g, step);

        if (!(slope < 0))
            break;

        double rate = fmin(1., 1. / sqrt(dot4(step, step))), trial = loss;

        for (int j = 0; j < 32; j++) {
            for (int i = 0; i < 4; i++)
                next[i] = p[i] + rate * step[i];

            trial = objective(s, next, grad);
            if (trial <= loss + .0001 * rate * slope)
                break;

            rate *= .5;
        }

        if (!(trial < loss))
            break;

        for (int i = 0; i < 4; i++) {
            change[i] = grad[i] - g[i];
            step[i] = next[i] - p[i];
            p[i] = next[i];
            g[i] = grad[i];
        }

        loss = trial;
        double sy = dot4(step, change);

        if (sy <= 1e-14)
            continue;

        double hy[4];

        for (int i = 0; i < 4; i++)
            hy[i] = dot4(h[i], change);

        double ratio = (1. + dot4(change, hy) / sy) / sy;

        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                h[i][j] += ratio * step[i] * step[j] - (hy[i] * step[j] + step[i] * hy[j]) / sy;
    }
}

void relief(Frame *f, Matches matches, float *scores, Point *motion) {
    void *mark = checkpoint();
    Grid g = f->camera.grid;
    Image high = elevation(f, GAP / 3), low = image(g.w, g.h), mean = image(g.w, g.h);

    gaussian(high, high, 1., 0, false);

    for (int j = 0; j < g.h; j++)
        for (int i = 0; i < g.w; i++)
            *at(low, i, j) = *at(high, imin((high.w - 1) / 3, i) * 3, imin((high.h - 1) / 3, j) * 3);

    gaussian(low, mean, 4. * PATCH / GAP, 0, false);
    Grid z = new_grid(g.w, g.h, pt(0, 0), GAP);

    for (int i = 0; i < g.w * g.h; i++) {
        double v = (low.p[i] - mean.p[i]) * .1;

        z.v[i] = pt(v, v * (2. * (i % g.w) / g.w - 1));
    }

    fit_parallax(f, z, matches, scores, motion);
    rewind_work(mark);
}

void fit_parallax(const Frame *f, Grid z, Matches matches, const float *scores, Point *motion) {
    void *mark = checkpoint();
    Grid g = z;

    g.v = motion;

    // The apparent shift per unit of height is a ray slope. Its change
    // across one window spans only that fraction of the full sweep.
    // Use these physical scales as a prior when the land is nearly flat
    // or all the measurable relief lies at one end of the window.
    // A view fitted to the whole strip is known within two degrees, and the
    // rays are already part of the camera fit.
    double ray = f->steepest, change = f->w * f->parallax / 8.;

    if (f->strip.n) {
        double doubt = M_PI / 90 * (1 + ray * ray);

        change *= doubt / ray;
        ray = doubt;
    }

    double tilt = 1. / (ray * ray), bend = 1. / (change * change);
    Surface s = {.terms = temporary((size_t)matches.n, sizeof(Match)),
                 .count = matches.n,
                 .coefficients = temporary(area(matches.n, BINS), sizeof(double))};

    double discrepancy = 0, xx = 0, xy = 0, yy = 0;

    for (int i = 0; i < matches.n; i++) {
        Point p = matches.a[i].p;

        s.terms[i] = (Match){sample_grid(&z, p), sample_grid(&g, p)};
        Point slope = s.terms[i].p;

        discrepancy += len2(sub(s.terms[i].d, matches.a[i].d));
        xx += slope.x * slope.x;
        xy += slope.x * slope.y;
        yy += slope.y * slope.y;
        double *values = s.coefficients + (size_t)i * BINS;

        for (int j = 0; j < BINS; j++)
            values[j] = scores[(size_t)i * BINS + j];

        for (int j = 0; j < SIDE; j++)
            spline_line(values + j, SIDE);

        for (int j = 0; j < SIDE; j++)
            spline_line(values + j * SIDE, 1);
    }

    // A sampled position has variance 1/12 per axis. Preserve the local
    // measurement where the two fields agree at that precision. Shrink
    // excess scatter towards the applied field, with more regularization
    // if the terrain cannot distinguish the two slope components.
    double variance = 2. / 12.;
    double excess = fmax(0., 1. - variance * matches.n / fmax(1e-12, discrepancy));
    double leverage = .5 * (xx + yy - hypot(xx - yy, 2. * xy));
    double prior = 1. - (1. - excess) * clamp(leverage * change * change / variance, 0, 1);

    s.precision[0] = s.precision[1] = tilt * prior;
    s.precision[2] = s.precision[3] = bend * prior;

    for (int i = 0; i < matches.n; i++) {
        Point d = matches.a[i].d;

        s.terms[i].d = add(d, mul(sub(s.terms[i].d, d), excess));
    }

    double parameters[4] = {0};

    optimize(s, parameters);
    if (!(dot4(parameters, parameters) < 2.25))
        reject("inconsistent terrain parallax");

    log_line("%s terrain %.4f %.4f %.4f %.4f", f->film->id, parameters[0], parameters[1], parameters[2],
             parameters[3]);

    for (int i = 0; i < g.w * g.h; i++) {
        Point b = z.v[i];

        motion[i].x += b.x * parameters[0] + b.y * parameters[2];
        motion[i].y += b.x * parameters[1] + b.y * parameters[3];
    }

    rewind_work(mark);
}
