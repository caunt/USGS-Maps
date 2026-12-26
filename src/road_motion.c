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
    const Profile **profiles = scratch_array((size_t)r.measured, sizeof(*profiles));
    double polarity = 0;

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

            profiles[used] = o->profile;
            centers[used++] = mul(sub(o->way->center, origin), 1. / spacing);
            v->normal = o->way->normal;
            v->weight = (float)fmin(1, 2.25 / eligible);
            const float *profile = o->profile->line;
            float high = 0, low = 0;

            for (int k = 0; k < LANE; k++) {
                high = fmaxf(high, profile[k]);
                low = fminf(low, profile[k]);
            }

            polarity += v->weight * (high * high - low * low);
        }

        j = end;
    }

    // Infer the prevailing road contrast from the whole training network.
    // Choosing polarity separately for each short transect can jump from
    // the road to its shadow, especially at a field boundary.
    float sign = polarity < 0 ? -1.f : 1.f;

#pragma omp parallel for schedule(static) num_threads(parallelism())

    for (int j = 0; j < used; j++) {
        Line *v = lines + j;
        const float *profile = profiles[j]->line;
        float raw[LANE];
        int best = 0;

        for (int k = 0; k < LANE; k++) {
            raw[k] = fmaxf(0, sign * profile[k] - .1f);
            if (sign * profile[k] > sign * profile[best])
                best = k;
        }

        filter_rows(raw, v->score, 1, LANE, ROAD_SIGMA / .5);
        v->peak = (best - LANE / 2) * .5;
        v->strength = v->weight * raw[best];
    }

    discard(profiles);
}

static Point camera_bias(const Line *lines, int used) {
    // The few roads of a corner say nothing about the rest of the film.
    if (used < 30)
        return pt(0, 0);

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

typedef struct {
    float *input, *output;
    int w, h;
    double sigma;
} Votes;

static void blur_vote(int j, void *arg) {
    Votes *v = arg;
    size_t offset = j * area(v->w, v->h);
    Image src = {v->w, v->h, v->input + offset}, out = {v->w, v->h, v->output + offset};

    gaussian(src, out, v->sigma, 0, true);
}

static void likelihood(float *total, int w, int h, double sigma, Point common, Point *moves,
                       double *power) {
    size_t n = area(w, h);
    float *scores = scratch_array(n * VOTES, sizeof(float));
    Votes work = {total, scores, w, h, sigma};

    parallel_for(VOTES, blur_vote, &work);

#pragma omp parallel for schedule(static) num_threads(parallelism())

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

// Measure the regional likelihood of a remaining displacement. Use the
// entire road response, including secondary peaks.
static void residual_field(Image evidence, const Line *lines, int n, const Point *centers, Grid field,
                           double spacing) {
    size_t cells = area(field.w, field.h);
    double sigma = 150. / spacing;
    float *votes = temporary(cells * VOTES, sizeof(float));

    for (int j = 0; j < n; j++) {
        int i = (int)lrint(centers[j].x), k = (int)lrint(centers[j].y);

        if (i < 0 || k < 0 || i >= field.w || k >= field.h)
            continue;

        const Line *l = lines + j;

        for (int b = 0; b < VOTES; b++) {
            double z = dot2(l->normal, bin(b)) * 2 + LANE / 2;
            int whole = (int)z;
            double val = l->score[whole] + (z - whole) * (l->score[whole + 1] - l->score[whole]);

            votes[b * cells + k * field.w + i] =
                (float)(votes[b * cells + k * field.w + i] + sqrt(l->weight) * val);
        }
    }

    Votes work = {votes, votes, field.w, field.h, sigma};

    parallel_for(VOTES, blur_vote, &work);

#pragma omp parallel for schedule(static) num_threads(parallelism())

    for (size_t i = 0; i < cells; i++) {
        double score[VOTES], avg = 0, spread = 0;
        int peak = 0;

        for (int b = 0; b < VOTES; b++) {
            score[b] = votes[b * cells + i] * 2 * M_PI * sigma * sigma;
            avg += score[b];
            spread += score[b] * score[b];
            if (score[b] > score[peak])
                peak = b;
        }

        avg /= VOTES;
        spread = sqrt(fmax(0, spread / VOTES - avg * avg));
        Point best = bin(peak), sum = {0};
        double norm = 0;

        for (int b = 0; b < VOTES; b++) {
            double weight = exp((score[b] - score[peak]) / fmax(.25, spread * .25));

            sum = add(sum, mul(bin(b), weight));
            norm += weight;
        }

        double difference = score[peak] - score[VOTES / 2];
        double gain = clamp(difference / (1. + spread), 0, 1);

        // A distinct central response is evidence for keeping the current
        // pose. The absence of a profile supplies no such evidence.
        if (evidence.p) {
            double central = fmax(0., score[VOTES / 2] - avg);
            double probability = exp(-difference / fmax(.25, spread * .25));

            evidence.p[i] = (float)(-expm1(-central) * probability);
        }

        if (len2(best) > 0)
            field.v[i] = mul(sum, gain / norm);
    }

    discard(votes);
}

Point *road_motion(Frame *f, RoadData *data, bool fine) {
    Grid g = f->camera.grid;
    Point *out = temporary(area(g.w, g.h), sizeof(Point));

    if (fine && fmax(f->scale.x, f->scale.y) > ROAD_SIGMA)
        f->road_evidence = image((g.w + 2) / 3 + 1, (g.h + 2) / 3 + 1);

    void *mark = checkpoint();
    Readings r = native_profiles(f, data, true);

    if (!fine)
        log_line("%s training road sections %d", f->film->id, r.measured);

    double spacing = g.gap * 3;
    Grid field = new_grid((g.w + 2) / 3 + 1, (g.h + 2) / 3 + 1, pt(0, 0), 3);
    Line *lines = temporary((size_t)r.measured, sizeof(Line));
    Point *centers = temporary((size_t)r.measured, sizeof(Point));

    measure_lines(r, lines, centers, f->origin, spacing);
    if (fine && fmax(f->scale.x, f->scale.y) > ROAD_SIGMA)
        residual_field(f->road_evidence, lines, r.measured, centers, field, spacing);
    else if (fine)
        refine_lines(lines, r.measured, centers, field, spacing);
    else
        vote_lines(lines, r.measured, centers, field, spacing);

    for (int j = 0; j < g.h; j++)
        for (int i = 0; i < g.w; i++)
            out[j * g.w + i] = sample_grid(&field, pt(i, j));

    rewind_work(mark);

    return out;
}

// The pooled displacement is well constrained across a valley road but
// poorly determined along it. Fit only the measured normal component.
typedef struct {
    double xx, xy, yy, bx, by, power;
} AxisFit;

void constrain_lines(Frame *f, RoadData *data, const Point *prior) {
    void *mark = checkpoint();
    Grid *g = &f->camera.grid;
    double spacing = g->gap * 3;
    Readings r = native_profiles(f, data, true);
    Grid field = new_grid((g->w + 2) / 3 + 1, (g->h + 2) / 3 + 1, pt(0, 0), 3);
    Line *lines = temporary(r.measured, sizeof(Line));
    Point *centers = temporary(r.measured, sizeof(Point));

    measure_lines(r, lines, centers, f->origin, spacing);
    residual_field((Image){0}, lines, r.measured, centers, field, spacing);
    size_t n = area(g->w, g->h);
    AxisFit *fit = temporary(n, sizeof(AxisFit));
    double along = 150. / g->gap, across = 2.;
    int reach = (int)ceil(3 * along);

    for (int i = 0; i < r.measured; i++) {
        Line *l = lines + i;
        Point p = mul(centers[i], 3), nrm = l->normal;
        double predicted = dot2(sample_grid(&field, p), nrm);
        double pos = LANE / 2 + predicted * 2.;
        int first = imax(1, (int)ceil(pos - 6 * ROAD_SIGMA));
        int last = imin(LANE - 2, (int)floor(pos + 6 * ROAD_SIGMA));
        int peak = first;

        for (int k = first + 1; k <= last; k++)
            if (l->score[k] > l->score[peak])
                peak = k;

        double center = l->score[LANE / 2], response = l->score[peak];
        const int zero = LANE / 2, distance = (int)(6 * ROAD_SIGMA);
        // Stationary features are observations too. A distinct central
        // response resists displacement from a neighbouring parallel way.
        double stationary =
            fmax(0., center - .5 * (l->score[zero - distance] + l->score[zero + distance]));
        double curvature = 2 * response - l->score[peak - 1] - l->score[peak + 1];
        double estimate = 0, confidence = 0;

        if (peak != first && peak != last && response > center && curvature > 0) {
            estimate =
                .5 * (peak - LANE / 2 + .5 * (l->score[peak + 1] - l->score[peak - 1]) / curvature);
            double mismatch = (predicted - estimate) / ROAD_SIGMA;

            if (estimate * predicted > 0)
                confidence = (response - center) / (1 + mismatch * mismatch);
        }

        if (confidence + stationary == 0.)
            continue;

        estimate *= confidence / (confidence + stationary);
        confidence = (confidence + stationary) * sqrt(l->weight);
        int x0 = imax(0, (int)p.x - reach), x1 = imin(g->w - 1, (int)p.x + reach);
        int y0 = imax(0, (int)p.y - reach), y1 = imin(g->h - 1, (int)p.y + reach);

        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                Point d = sub(pt(x, y), p);
                double u = dot2(d, nrm) / across, v = (d.x * nrm.y - d.y * nrm.x) / along;
                if (u * u + v * v > 9.)
                    continue;

                double w = confidence * exp(-.5 * (u * u + v * v));
                AxisFit *q = fit + y * g->w + x;
                q->xx += w * nrm.x * nrm.x;
                q->xy += w * nrm.x * nrm.y;
                q->yy += w * nrm.y * nrm.y;
                q->bx += w * nrm.x * estimate;
                q->by += w * nrm.y * estimate;
                q->power += w * estimate * estimate;
            }
    }

    Point *delta = temporary(n, sizeof(Point));

    for (size_t i = 0; i < n; i++) {
        AxisFit q = fit[i];

        q.xx += 1.;
        q.yy += 1.;
        if (prior) {
            q.bx += 10. * prior[i].x;
            q.by += 10. * prior[i].y;
        }

        double det = q.xx * q.yy - q.xy * q.xy;
        Point correction = pt((q.yy * q.bx - q.xy * q.by) / det, (q.xx * q.by - q.xy * q.bx) / det);

        double gain = 1.;

        if (!prior) {
            // Without an optical anchor, require different road directions.
            // The regularized normal equations give the reduction in
            // profile error as d dot (b + d).
            double mass = fit[i].xx + fit[i].yy;
            double weak = mass - hypot(fit[i].xx - fit[i].yy, 2 * fit[i].xy);
            double explained = dot2(correction, pt(q.bx, q.by)) + len2(correction);
            double variance = len2(f->scale) / 12.;
            double noise = mass * ROAD_SIGMA * ROAD_SIGMA;

            // The solution already includes the unit prior. Scale its
            // confidence continuously so repeated observations can resolve
            // a real displacement smaller than one scanner sample.
            double power = len2(correction);

            gain = clamp(weak / fmax(1.e-12, mass), 0., 1.) *
                   clamp(explained / fmax(1.e-12, q.power + noise), 0., 1.) * power /
                   fmax(1.e-12, power + variance);
        }

        delta[i] = mul(correction, .1 * gain / sqrt(1. + len2(correction) / 25.));
    }

    update_grid(g, delta);
    rewind_work(mark);
}

// Shadows and seasons can shift an image match over a whole region. Try
// no part of a drift up to all of it, and keep the part that puts the
// training roads of the film closest to the same roads on the map. The
// image alone decides only where no road is near.
void keep_roads(Frame *f, RoadData *data, Point *drift) {
    enum { PARTS = 5 };

    void *mark = checkpoint();
    const Grid *g = &f->camera.grid;
    double spacing = g->gap * 3, sigma = 150. / spacing;
    int w = (g->w + 2) / 3 + 1, h = (g->h + 2) / 3 + 1;
    Readings r = native_profiles(f, data, true);
    Line *lines = temporary((size_t)r.measured, sizeof(Line));
    Point *centers = temporary((size_t)r.measured, sizeof(Point));
    Image part = image(w, h), best = image(w, h), score = image(w, h);
    Grid field = *g;

    measure_lines(r, lines, centers, f->origin, spacing);
    field.v = drift;

    for (int t = 0; t < PARTS; t++) {
        double share = (double)t / (PARTS - 1);

        memset(score.p, 0, count_pixels(score) * sizeof(float));

        for (int i = 0; i < r.measured; i++) {
            const Line *l = lines + i;
            int x = (int)lrint(centers[i].x), y = (int)lrint(centers[i].y);

            if (x < 0 || y < 0 || x >= w || y >= h)
                continue;

            Point move = sample_grid(&field, add(f->origin, mul(centers[i], spacing)));
            double z = clamp(20 * share * dot2(l->normal, move) + LANE / 2, 0, LANE - 2);
            int k = (int)z;

            *at(score, x, y) +=
                (float)(l->weight * (l->score[k] + (z - k) * (l->score[k + 1] - l->score[k])));
        }

        gaussian(score, score, sigma, 0, true);

        for (size_t i = 0; i < count_pixels(score); i++) {
            double value = score.p[i] * 2 * M_PI * sigma * sigma + 1e-3 * share;

            if (t && value < best.p[i])
                continue;

            best.p[i] = (float)value;
            part.p[i] = (float)share;
        }
    }

    for (int y = 0; y < g->h; y++)
        for (int x = 0; x < g->w; x++)
            drift[y * g->w + x] = mul(drift[y * g->w + x], linear(part, x / 3., y / 3.));

    rewind_work(mark);
}
