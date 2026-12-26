#include "vision.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    double position, strength;
} LinePeak;

static LinePeak line_position(Image im, Point p, Point n, int polarity) {
    const LinePeak missing = {0};
    double a[17] = {0}, b[17] = {0}, score[17] = {0};
    Point t = pt(n.y, -n.x);

    for (int k = -8; k <= 8; k++) {
        Point mid = add(p, mul(n, k));

        for (int j = -5; j <= 5; j++) {
            Point d = add(mid, mul(t, j));
            double v = sample(im, d.x, d.y);

            if (v <= 1)
                return missing;

            if (j <= 0)
                a[k + 8] += v / 6;

            if (j >= 0)
                b[k + 8] += v / 6;
        }
    }

    // Require a ridge extending across both halves of the profile.
    int peak = 0, sign = 1;

    for (int k = 3; k < 14; k++) {
        double al = a[k] - a[k - 3], ar = a[k] - a[k + 3], bl = b[k] - b[k - 3], br = b[k] - b[k + 3];
        double light = fmin(fmin(al, ar), fmin(bl, br)), dark = -fmax(fmax(al, ar), fmax(bl, br));

        score[k] = fmax(0, fmax(light, dark));
        if (score[k] > score[peak]) {
            peak = k;
            sign = light > dark ? 1 : -1;
        }
    }

    if (sign != polarity || peak <= 3 || peak >= 13 || score[peak] < 4)
        return missing;

    double second = 0;

    for (int k = 3; k < 14; k++)
        if (abs(k - peak) > 2)
            second = fmax(second, score[k]);

    double s = score[peak], curvature = 2 * s - score[peak - 1] - score[peak + 1];

    if (curvature <= 0 || second >= s * .85)
        return missing;

    double dx = .5 * (score[peak + 1] - score[peak - 1]) / curvature;

    return (LinePeak){peak - 8 + dx, s - second};
}

// Find a linear feature and its contrast polarity at 5 m resolution. The
// ten-pixel margin keeps every sample inside the training block.
static int ridge_normal(Image ref, int i, int j, Point *center, Point *normal) {
    const int nx[] = {3, 3, 2, 1, 0, -1, -2, -3}, ny[] = {0, 1, 2, 3, 3, 3, 2, 1};
    int left = i * GAP, top = j * GAP;
    int lo = imax(left, (4 * PATCH) * (i / 8) + 10),
        hi = imin(left + GAP, imin(ref.w - 10, (4 * PATCH) * (i / 8 + 1) - 10));
    int u = imax(top, (4 * PATCH) * (j / 8) + 10),
        v = imin(top + GAP, imin(ref.h - 10, (4 * PATCH) * (j / 8 + 1) - 10));
    double best = 0;
    Point p = {0}, axis = {0};
    int polarity = 0;

    for (int y = u; y < v; y += 2)
        for (int x = lo; x < hi; x += 2) {
            const float *s = at(ref, x, y);
            if (*s <= 1)
                continue;

            for (int k = 0; k < 8; k++) {
                int dn = ny[k] * ref.w + nx[k], dt = nx[k] * ref.w - ny[k];
                double l = s[0] - s[-dn], r = s[0] - s[dn];
                if (l * r <= 0)
                    continue;

                int sign = l > 0 ? 1 : -1;
                // A point can have strong contrast on both sides. A line
                // must also extend past the centre in a tangent direction.
                if (sign > 0 ? fmax(s[dt], s[-dt]) <= fmin(s[dn], s[-dn])
                             : fmin(s[dt], s[-dt]) >= fmax(s[dn], s[-dn]))
                    continue;

                double response = fmin(fabs(l), fabs(r)) - .5 * fabs(s[dt] - s[-dt]);
                if (response > best) {
                    best = response;
                    p = pt(x, y);
                    axis = pt(nx[k], ny[k]);
                    polarity = sign;
                }
            }
        }

    if (best < 6)
        return 0;

    *center = p;
    *normal = mul(axis, 1. / length(axis));

    return polarity;
}

enum { XX, YY, XY, BX, BY, SS, CHANNELS };

// Each line constrains only the motion across it. Accumulate the normal
// equations at the four surrounding camera knots.
static void observe_line(Image *moments, Point p, Point n, double displacement, double w) {
    double ux = p.x / (2 * GAP), uy = p.y / (2 * GAP);

    for (int dv = 0; dv < 2; dv++)
        for (int du = 0; du < 2; du++) {
            int cx = (int)ux + du, cy = (int)uy + dv;
            double wt = w * (1. - fabs(ux - cx)) * (1. - fabs(uy - cy));
            *at(moments[XX], cx, cy) += (float)(n.x * n.x * wt);
            *at(moments[YY], cx, cy) += (float)(n.y * n.y * wt);
            *at(moments[XY], cx, cy) += (float)(n.x * n.y * wt);
            *at(moments[BX], cx, cy) += (float)(n.x * displacement * wt);
            *at(moments[BY], cx, cy) += (float)(n.y * displacement * wt);
            *at(moments[SS], cx, cy) += (float)(displacement * displacement * wt);
        }
}

static void sample_lines(Frame *f, Image *moments, Image groups[2][CHANNELS], const Point *prior,
                         double uncertainty) {
    Image ref = f->detail, scan = render(f, .5, false);
    const Grid *g = &f->camera.grid;

    for (int j = 0; j < ref.h / GAP; j++)
        for (int i = 0; i < ref.w / GAP; i++) {
            Point p, n;
            if (reserved(i / 4, j / 4))
                continue;

            int polarity = ridge_normal(ref, i, j, &p, &n);
            if (!polarity)
                continue;

            int x = (int)lrint(p.x / (2 * GAP)), y = (int)lrint(p.y / (2 * GAP));
            double projection = dot2(prior[y * g->w + x], n);

            LinePeak a = line_position(ref, p, n, polarity);
            if (!a.strength || fabs(a.position) > 1.5)
                continue;

            LinePeak b = line_position(scan, p, n, polarity);
            if (!b.strength)
                continue;

            double displacement = (b.position - a.position) * 5;
            double w =
                fmin(1, a.strength * b.strength / (20 * 20)) / (1 + displacement * displacement / 225.);
            observe_line(groups[(i / 4 + j / 4) & 1], p, n, displacement, w);
            if (fabs(projection) >= uncertainty && projection * displacement <= 0)
                continue;

            double error = displacement - projection;
            double precision = uncertainty ? projection * projection /
                                                 (projection * projection + uncertainty * uncertainty)
                                           : 1.;
            observe_line(moments, p, n, displacement + .5 * precision * (projection - displacement),
                         w / (1. + error * error / 36.));
        }

    discard(scan.p);
}

// Straight features only measure motion across their normals. Both
// training groups must independently constrain both axes before a
// crossing can refine the camera without a nearby mapped road.
static Point crossing_motion(Image groups[2][CHANNELS], int k, Point prior, double variance) {
    const double area_factor = 2. * M_PI * 6. * 6.;
    double noise = 0;
    Point estimates[2];

    for (int i = 0; i < 2; i++) {
        const Image *a = groups[i];
        double xx = a[XX].p[k], yy = a[YY].p[k], xy = a[XY].p[k];
        double u = a[BX].p[k], v = a[BY].p[k], mass = xx + yy;
        double support = .5 * (mass - hypot(xx - yy, 2 * xy)) * area_factor;

        if (support < 2. || mass * area_factor < 8.)
            return prior;

        double det = xx * yy - xy * xy;
        Point d = pt((u * yy - v * xy) / det, (v * xx - u * xy) / det);

        estimates[i] = d;
        double scatter = fmax(0., a[SS].p[k] - u * d.x - v * d.y) / mass;

        // Quantization of the two 5 m profiles also limits precision.
        noise += (scatter + 2. * 25. / 12.) / support;
    }

    double difference = len2(sub(estimates[0], estimates[1]));

    if (difference > ROAD_SIGMA * ROAD_SIGMA)
        return prior;

    Point d = sub(mul(add(estimates[0], estimates[1]), .5), prior);
    double power = len2(d);
    // Both estimates come from the same sampled negative. Their shared
    // quantization uncertainty does not shrink with the number of lines.
    double gain = fmax(0., 1. - (variance + .25 * (noise + difference)) / fmax(1e-12, power));

    return add(prior, mul(d, gain / sqrt(1. + power / (ROAD_SIGMA * ROAD_SIGMA))));
}

typedef struct {
    Image orientation[3], density, dx, dy, weight;
} Neighbours;

static double resolved(Point motion) {
    double t = clamp(length(motion) / 5. - 1., 0., 1.);

    return t * t * (3. - 2. * t);
}

// A road correction can be smaller than a map pixel yet still measurable
// on the negative. Measure the reduction in squared error it predicts
// along the observed image normals. A perpendicular or conflicting
// prediction contributes no evidence.
static double line_agreement(Image *moments, int k, Point road, double variance) {
    double xx = moments[XX].p[k], yy = moments[YY].p[k], xy = moments[XY].p[k];
    double signal = moments[SS].p[k], mass = xx + yy;

    if (mass <= 0 || len2(road) <= variance)
        return 0.;

    double projection = xx * road.x * road.x + yy * road.y * road.y + 2. * xy * road.x * road.y;
    double agreement = road.x * moments[BX].p[k] + road.y * moments[BY].p[k];
    double noise = mass * (ROAD_SIGMA * ROAD_SIGMA + variance);

    return clamp((2. * agreement - projection) / fmax(1e-12, signal + noise), 0., 1.) *
           (1. - variance / len2(road));
}

// Local line normals constrain one component each. Use their second moments
// to measure directional support over the same footprint as the optical fit.
static Neighbours surroundings(const Grid *g, Image *moments, const Point *roads) {
    int w = g->w, h = g->h;
    Neighbours n = {.density = image(w, h), .dx = image(w, h), .dy = image(w, h), .weight = image(w, h)};

    for (int k = 0; k < w * h; k++) {
        double confidence = resolved(roads[k]);

        n.dx.p[k] = (float)(roads[k].x * confidence);
        n.dy.p[k] = (float)(roads[k].y * confidence);
        n.weight.p[k] = (float)confidence;
        n.density.p[k] = moments[XX].p[k] + moments[YY].p[k];
    }

    gaussian(n.density, n.density, 12., 0, true);

    for (int j = 0; j < 3; j++) {
        n.orientation[j] = image(w, h);
        gaussian(moments[j], n.orientation[j], 6., 0, true);
    }

    gaussian(n.dx, n.dx, 6., 0, true);
    gaussian(n.dy, n.dy, 6., 0, true);
    gaussian(n.weight, n.weight, 6., 0, true);

    return n;
}

// Extend a displacement over a texture gap only if surrounding features
// support it. A resolved optical measurement anchors gaps in the road data.
static Point fill_gap(const Neighbours *n, int k, Point road, Point optical, double mix, double mobility,
                      double *certainty) {
    const double area_factor = 2. * M_PI * 6. * 6.;
    double a = n->orientation[XX].p[k], b = n->orientation[YY].p[k], c = n->orientation[XY].p[k];
    double mass = area_factor * (a + b), weak = .5 * area_factor * fmax(0., a + b - hypot(a - b, 2 * c));
    double outer = fmax(0, 4. * area_factor * n->density.p[k] - mass);

    // Normalize by the 5 m image pitch and half the native profile step.
    double line = clamp(len2(road) / 25., 0., 1.), photo = clamp(len2(optical) / (.25 * .25), 0., 1.);
    double energy = fmax(line, photo);

    *certainty = energy * energy;
    double extent = resolved(road);
    // The weaker axis controls extrapolation. Only count both directions
    // when an independent optical shift anchors the normal equations.
    // Between a native vote (2 m) and a reference sample (5 m), trust
    // the weak direction only where the optical estimate is uncertain.
    double supported = clamp((length(road) - 2.) / 3., 0., 1.);
    double blend = supported + photo * (extent - supported);
    double information = mass + blend * (weak - mass);
    double transfer = exp(-information) * (-expm1(-outer));
    Point neighbor = mul(pt(n->dx.p[k], n->dy.p[k]), 1. / (.1 + n->weight.p[k]));
    Point prior = add(mul(road, extent), mul(neighbor, 1. - extent));

    // Temper a conflicting optical correction along the measured normal.
    // Preserve motion along the line and require redundant observations.
    double conflict = fmax(0., -dot2(road, optical));
    double confidence = mass / (mass + 1.) * clamp((mass - 2.) * .5, 0., 1.);
    // A well-defined zero offset anchors the normal component. Account
    // for quantization of the half-metre samples when estimating direction.
    double variance = .5 * .5 / 12.;
    double share = conflict / (len2(road) + variance + mobility * conflict);

    return add(mul(prior, transfer * mix), mul(road, share * confidence * (1. - extent)));
}

void refine_ridges(Frame *f, Point *delta) {
    void *mark = checkpoint();
    const Grid *g = &f->camera.grid;
    Image moments[CHANNELS], groups[2][CHANNELS];

    for (int i = 0; i < CHANNELS; i++) {
        moments[i] = image(g->w, g->h);

        for (int j = 0; j < 2; j++)
            groups[j][i] = image(g->w, g->h);
    }

    // A consistent fine contour fit already resolves both directions. In
    // underexposed, rough terrain where the two scales disagree, ridges resolve
    // motion across it within the uncertainty of the native road filter.
    bool ambiguous = f->shadows && f->rugged && !f->refine_drift && f->road_evidence.p;

    sample_lines(f, moments, groups, delta, ambiguous ? ROAD_SIGMA : 0.);

    for (int i = 0; i < CHANNELS; i++) {
        gaussian(moments[i], moments[i], 1, 0, true);

        for (int j = 0; j < 2; j++)
            gaussian(groups[j][i], groups[j][i], 6., 0, true);
    }

    Point *base = temporary(area(g->w, g->h), sizeof(Point));

    guided_exposure(f, base);
    Image weight = image(g->w, g->h);
    Image dx = image(g->w, g->h), dy = image(g->w, g->h), freedom = image(g->w, g->h);

    Neighbours near = {0};

    if (ambiguous)
        near = surroundings(g, moments, delta);

    Point *regional = temporary(area(g->w, g->h), sizeof(Point));

    for (int k = 0; k < g->w * g->h; k++) {
        double xx = moments[XX].p[k] + .007, yy = moments[YY].p[k] + .007, xy = moments[XY].p[k];
        double u = moments[BX].p[k], v = moments[BY].p[k], det = xx * yy - xy * xy;
        Point shift = pt((u * yy - v * xy) / det, (v * xx - u * xy) / det);
        double coherence = (u * shift.x + v * shift.y) / fmax(1.e-6, moments[SS].p[k]);
        double mix = .007 / (xx + yy - .007);
        double extent = resolved(delta[k]);

        if (!ambiguous) {
            double gain = line_agreement(moments, k, delta[k], len2(f->scale) / 12.);

            weight.p[k] = (float)(extent + (1. - extent) * (1. - mix) * gain);
        } else {
            double certainty;
            double support = (1. - mix) * sqrt(clamp(coherence, 0, 1));
            double x = (f->origin.x - f->extent.left) / GAP + k % g->w;
            double y = (f->origin.y - f->extent.top) / GAP + k / g->w;
            // A central response suppresses extra motion. It still constrains
            // an optical correction that disagrees with the road profile.
            double mobility = 1. - linear(f->road_evidence, x / 3., y / 3.);
            Point nearby = fill_gap(&near, k, delta[k], base[k], mix * mobility, mobility, &certainty);

            weight.p[k] = (float)(mobility * certainty * (extent + (1. - extent) * support));
            regional[k] = mul(nearby, certainty);
        }

        double strength = len2(base[k]);
        double full = f->refine_drift ? 1. + strength / (strength + len2(f->scale) / 12.) : 1.;
        Point correction = mul(shift, sqrt(fmax(0, coherence)) / sqrt(1 + len2(shift) / 144));
        Point optical = mul(base[k], full);

        delta[k] = add(correction, mul(optical, mix));
        dx.p[k] = (float)(delta[k].x - optical.x);
        dy.p[k] = (float)(delta[k].y - optical.y);
        freedom.p[k] = (float)mix;
    }

    // Project the line corrections onto the image motion measured at
    // the broader scale. Only adjust the less constrained directions.
    Image support = image(g->w, g->h);

    gaussian(dx, dx, 6., 0, true);
    gaussian(dy, dy, 6., 0, true);
    gaussian(freedom, support, 6., 0, true);

    for (int k = 0; k < g->w * g->h; k++) {
        Point drift = pt(dx.p[k], dy.p[k]);

        Point shift = sub(delta[k], mul(drift, freedom.p[k] / fmax(.125, support.p[k])));

        Point extra = add(regional[k], mul(sub(shift, base[k]), weight.p[k]));

        delta[k] = crossing_motion(groups, k, add(base[k], extra), len2(f->scale) / 12.);
    }

    rewind_work(mark);
}
