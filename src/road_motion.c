#include "road.h"
#include <string.h>

enum { VOTES = 225 };

static Point bin(int i) {
    return pt(-14 + 2 * (i % 15), -14 + 2 * (i / 15));
}

typedef struct {
    int x, y;
    float weight, score[LANE];
    Point normal;
} Line;

static Point camera_bias(Readings r, Line *lines, Point origin, double spacing) {
    double *design = temporary(area(r.measured, 2), sizeof(double));
    double *peak = temporary((size_t)r.measured, sizeof(double));
    double *importance = temporary((size_t)r.measured, sizeof(double));
    int used = 0;

    for (int j = 0; j < r.n;) {
        int end = j + 1;

        while (end < r.n && r.obs[end].way->key == r.obs[j].way->key)
            end++;

        int eligible = 0;

        for (int i = j; i < end; i++)
            eligible += r.obs[i].profile != NULL;

        for (int i = j; i < end; i++) {
            Observation *o = r.obs + i;

            if (!o->profile)
                continue;

            Line *v = lines + used;

            v->normal = o->way->normal;
            Point p = mul(sub(o->way->center, origin), 1. / spacing);

            v->x = (int)lrint(p.x);
            v->y = (int)lrint(p.y);
            v->weight = (float)fmin(1, 2.25 / eligible);
            float raw[LANE];
            int best = 0;

            for (int k = 0; k < LANE; k++) {
                raw[k] = fmaxf(0, o->profile->line[k] - .1f);
                if (o->profile->line[k] > o->profile->line[best])
                    best = k;
            }

            filter_rows(raw, v->score, 1, LANE, 3.);
            peak[used] = (best - 60) * .5;
            importance[used] = v->weight * raw[best];
            design[2 * used] = v->normal.x;
            design[2 * used + 1] = v->normal.y;
            used++;
        }

        j = end;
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

Point *road_motion(const Frame *f, RoadData *data) {
    Grid g = f->camera.grid;
    Point *out = temporary(area(g.w, g.h), sizeof(Point));
    void *mark = checkpoint();
    Readings r = native_profiles(f, data, true);

    log_line("%s training road sections %d", f->film->id, r.measured);
    double spacing = g.gap * 3;
    Grid field = new_grid((g.w + 2) / 3 + 1, (g.h + 2) / 3 + 1, pt(0, 0), 3);
    Line *lines = temporary((size_t)r.measured, sizeof(Line));
    Point common = camera_bias(r, lines, f->origin, spacing);
    int halo = (int)ceil(4 * 500 / spacing) + 1;

    for (int y = 0; y < field.h; y += 160)
        for (int x = 0; x < field.w; x += 256) {
            int left = imax(0, x - halo), top = imax(0, y - halo);
            int w = imin(field.w, x + 256 + halo) - left, h = imin(field.h, y + 160 + halo) - top;
            size_t n = area(w, h);
            void *block = checkpoint();
            float *votes = temporary(n * VOTES, sizeof(float));
            bool any = false;

            for (int j = 0; j < r.measured; j++) {
                Line *line = lines + j;
                int i = line->x - left, k = line->y - top;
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

    for (int j = 0; j < g.h; j++)
        for (int i = 0; i < g.w; i++)
            out[j * g.w + i] = sample_grid(&field, pt(i, j));

    rewind_work(mark);

    return out;
}
