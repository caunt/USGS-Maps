#include "road.h"
#include <string.h>

enum { VOTES = 225 };

static Point bin(int i) {
    return pt(-14 + 2 * (i % 15), -14 + 2 * (i / 15));
}

typedef struct {
    double peak, strength;
    float weight, score[LANE];
    Point normal;
} Line;

static void measure_lines(Readings r, Line *lines, Point *centers, Point origin, double spacing) {
    int used = 0;

    for (int j = 0; j < r.n;) {
        int end = j + 1;

        while (end < r.n && r.obs[end].way->key == r.obs[j].way->key)
            end++;

        int eligible = 0;

        for (int i = j; i < end; i++)
            eligible += r.obs[i].profile != NULL;

        for (int i = j; i < end; i++) {
            const Observation *o = r.obs + i;

            if (!o->profile)
                continue;

            Line *v = lines + used;

            centers[used++] = mul(sub(o->way->center, origin), 1. / spacing);
            v->normal = o->way->normal;
            v->weight = (float)fmin(1, 2.25 / eligible);
            float raw[LANE];
            int best = 0;

            for (int k = 0; k < LANE; k++) {
                raw[k] = fmaxf(0, o->profile->line[k] - .1f);
                if (o->profile->line[k] > o->profile->line[best])
                    best = k;
            }

            filter_rows(raw, v->score, 1, LANE, ROAD_SIGMA / .5);
            v->peak = (best - LANE / 2) * .5;
            v->strength = v->weight * raw[best];
        }

        j = end;
    }
}

static Point camera_bias(const Line *lines, int used) {
    double *design = temporary(area(used, 2), sizeof(double));
    double *peak = temporary((size_t)used, sizeof(double));
    double *importance = temporary((size_t)used, sizeof(double));

    for (int i = 0; i < used; i++) {
        peak[i] = lines[i].peak;
        importance[i] = lines[i].strength;
        design[2 * i] = lines[i].normal.x;
        design[2 * i + 1] = lines[i].normal.y;
    }

    double coeff[2] = {0};

    fit_linear(design, peak, importance, used, 2, 1, coeff);
    Point common = pt(coeff[0], coeff[1]);

    for (int i = 0; i < used; i++)
        peak[i] = fabs(peak[i] - dot2(lines[i].normal, common));

    double spread = percentile(peak, used, .5);

    return mul(common, fmax(0., 1 - spread / fmax(1e-8, length(common))));
}

static void likelihood(float *total, int w, int h, double sigma, Point common, Point *moves,
                       double *power) {
    size_t n = area(w, h);
    float *scores = temporary(n * VOTES, sizeof(float));

    for (int j = 0; j < VOTES; j++) {
        Image src = {w, h, total + j * n}, out = {w, h, scores + j * n};

        gaussian(src, out, sigma, 0, true);
    }

    for (size_t i = 0; i < n; i++) {
        double result[VOTES], mean = 0, top = -INFINITY;
        int best = 0;

        for (int j = 0; j < VOTES; j++) {
            double raw = scores[j * n + i] * (2 * M_PI * sigma * sigma);

            top = fmax(raw, top);
            mean += raw;
            result[j] = raw - .014 * len2(bin(j));
            if (result[j] > result[best])
                best = j;
        }

        if (power)
            power[i] = top - mean / VOTES;

        Point p = bin(best), move = {0};
        double sum = 0;

        for (int j = 0; j < VOTES; j++) {
            Point q = bin(j);

            if (len2(sub(p, q)) >= 36)
                continue;

            double weight = exp((result[j] - result[best]) / .38);

            move = add(move, mul(q, weight));
            sum += weight;
        }

        move = sub(mul(move, 1 / sum), common);
        double m = length(move) / 5.;

        moves[i] = add(common, mul(move, tanh(m) / fmax(m, 1e-8)));
    }

    discard(scores);
}

// Road profiles observe displacement only across the road. Solve for
// both components using nearby profiles with different normal directions.
static Point local_displacement(const Line *lines, const Point *centers, Indices group, Point center,
                                double radius) {
    const double widths[] = {8., 4., 2.};
    Point move = {0};
    double support = 0;

    for (int pass = 0; pass < 3; pass++) {
        const double prior = .125;
        double xx = prior, yy = prior, xy = 0, xb = 0, yb = 0;

        for (int j = 0; j < group.n; j++) {
            int i = group.ids[j];
            Point normal = lines[i].normal;
            double distance = len2(sub(centers[i], center)) / (radius * radius);
            double error = (lines[i].peak - dot2(move, normal)) / widths[pass];
            double w = lines[i].strength * exp(-.5 * distance) / (1 + error * error);

            xx += w * normal.x * normal.x;
            xy += w * normal.x * normal.y;
            yy += w * normal.y * normal.y;
            xb += w * normal.x * lines[i].peak;
            yb += w * normal.y * lines[i].peak;
        }

        double det = xx * yy - xy * xy;

        move = pt((xb * yy - yb * xy) / det, (yb * xx - xb * xy) / det);
        support = .5 * (xx + yy - hypot(xx - yy, 2 * xy)) - prior;
    }

    // Use the weaker direction. A single straight road cannot move the image.
    double gain = clamp((support - 3.) / 3., 0., 1.);
    double scale = 1. + 6. * support / (support + 1.);

    return mul(move, gain * fmin(1 / sqrt(1. + len2(move) / (scale * scale)),
                                 2 * ROAD_SIGMA / fmax(1.e-9, length(move))));
}

static void refine_lines(Line *lines, int n, const Point *centers, Grid field, double spacing) {
    for (int i = 0; i < n; i++) {
        Line *v = lines + i;
        int best = 0;

        for (int k = 1; k < LANE; k++)
            if (v->score[k] > v->score[best])
                best = k;

        const float *peak = v->score + best;
        double offset = 0;

        if (best > 0 && best < LANE - 1)
            offset = .5 * (peak[1] - peak[-1]) / fmax(1e-7, 2. * peak[0] - peak[-1] - peak[1]);

        v->peak = (best - LANE / 2 + offset) * .5;
        v->strength = (double)peak[0] * peak[0] * sqrt(v->weight);
    }

    Tree *index = tree_build(centers, n);
    double radius = 150. / spacing;

    for (int i = 0; i < field.w * field.h; i++) {
        Point p = pt(i % field.w, i / field.w);
        Indices near = around(index, p, 3 * radius);

        field.v[i] = local_displacement(lines, centers, near, p, radius);
        discard(near.ids);
    }
}

static void vote_lines(const Line *lines, int count, const Point *centers, Grid field, double spacing) {
    Point common = camera_bias(lines, count);
    int halo = (int)ceil(4 * 500 / spacing) + 1;

    for (int y = 0; y < field.h; y += 160)
        for (int x = 0; x < field.w; x += 256) {
            int left = imax(0, x - halo), top = imax(0, y - halo);
            int w = imin(field.w, x + 256 + halo) - left, h = imin(field.h, y + 160 + halo) - top;
            size_t n = area(w, h);
            void *block = checkpoint();
            float *votes = temporary(n * VOTES, sizeof(float));
            bool any = false;

            for (int j = 0; j < count; j++) {
                const Line *line = lines + j;
                int i = (int)lrint(centers[j].x) - left, k = (int)lrint(centers[j].y) - top;
                if (i < 0 || k < 0 || i >= w || k >= h)
                    continue;

                any = true;

                for (int b = 0; b < VOTES; b++) {
                    int z = (int)lrint(dot2(line->normal, bin(b)) * 2 + 60);
                    votes[b * n + k * w + i] += line->score[z] * line->weight;
                }
            }

            if (any) {
                Point *local = temporary(n, sizeof(Point)), *regional = temporary(n, sizeof(Point));
                double *power = temporary(n, sizeof(double));
                likelihood(votes, w, h, 75 / spacing, common, local, power);
                likelihood(votes, w, h, 500 / spacing, common, regional, NULL);

                for (int j = y; j < imin(y + 160, field.h); j++)
                    for (int i = x; i < imin(x + 256, field.w); i++) {
                        int k = (j - top) * w + i - left;
                        double p = power[k] * power[k], mix = p / (p + 2.25 * 2.25);
                        field.v[j * field.w + i] = add(mul(local[k], mix), mul(regional[k], 1 - mix));
                    }
            }

            rewind_work(block);
        }
}

Point *road_motion(const Frame *f, RoadData *data, bool fine) {
    Grid g = f->camera.grid;
    Point *out = temporary(area(g.w, g.h), sizeof(Point));
    void *mark = checkpoint();
    Readings r = native_profiles(f, data, true);

    if (!fine)
        log_line("%s training road sections %d", f->film->id, r.measured);

    double spacing = g.gap * 3;
    Grid field = new_grid((g.w + 2) / 3 + 1, (g.h + 2) / 3 + 1, pt(0, 0), 3);
    Line *lines = temporary((size_t)r.measured, sizeof(Line));
    Point *centers = temporary((size_t)r.measured, sizeof(Point));

    measure_lines(r, lines, centers, f->origin, spacing);
    if (fine)
        refine_lines(lines, r.measured, centers, field, spacing);
    else
        vote_lines(lines, r.measured, centers, field, spacing);

    for (int j = 0; j < g.h; j++)
        for (int i = 0; i < g.w; i++)
            out[j * g.w + i] = sample_grid(&field, pt(i, j));

    rewind_work(mark);

    return out;
}
