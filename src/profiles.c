#include "road.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    float score[LANE], continuity[LANE];
} Ridge;

enum { DISPS = 29, CELLS = DISPS * DISPS };

typedef struct {
    float votes[2][CELLS];
} Ballot;

static Point delta(int k) {
    return pt((k / DISPS) * 2 - 28, (k % DISPS) * 2 - 28);
}

static Ridge scaled(const Profile *p, double width, int polarity, bool wide) {
    int n = wide ? WIDE_LANE : LANE;
    float v[3 * WIDE_LANE], g[3 * WIDE_LANE], slow[3 * WIDE_LANE], strength[3 * WIDE_LANE];

    for (int j = 0; j < 3; j++)
        for (int k = 0; k < n; k++)
            v[j * n + k] = p->rows[j][k + (wide ? 0 : 80)] * (float)polarity;

    filter_rows(v, g, 3, n, 2.7 * width);
    filter_rows(v, slow, 3, n, 10.5 * width);
    int side = (int)lrint(7 * width);

    for (int i = 0; i < 3; i++) {
        float *a = g + i * n, *s = strength + i * n;
        double power = 0;

        for (int j = 0; j < n; j++) {
            double d = a[j] - slow[i * n + j];

            power += d * d;
        }

        double amplitude = sqrt(4 + power / n);

        for (int j = 0; j < n; j++) {
            double l = a[j] - a[(j + n - side) % n], r = a[j] - a[(j + side) % n];

            s[j] = (float)((.75 * (a[j] - slow[i * n + j]) + .25 * fmin(l, r)) / amplitude);
        }
    }

    Ridge out = {0};

    for (int k = 0; k < LANE; k++) {
        int x = k + (wide ? 80 : 0);
        float sum = 0, stay = INFINITY;

        for (int i = 0; i < 3; i++) {
            const float *s = strength + i * n;
            float peak = -INFINITY;

            for (int j = imax(0, x - 3); j <= imin(n - 1, x + 3); j++)
                peak = fmaxf(peak, s[j]);

            stay = fminf(stay, peak);
            sum += s[x];
        }

        if (x >= imax(7, side) && x < n - imax(7, side))
            out.score[k] = .2f * sum + .4f * stay;

        out.continuity[k] = stay;
    }

    return out;
}

int integer_order(const void *a, const void *b) {
    const int *x = a, *y = b;

    return (*x > *y) - (*x < *y);
}

static void vote(Reading *r, Ballot *b) {
    float values[2 * LANE], filtered[2 * LANE];
    Ridge bright = scaled(r->view, 1., 1, false);

    for (int k = 0; k < LANE; k++) {
        values[k] = fmaxf(0, fminf(1.8f, r->view->line[k] - .18f));
        values[LANE + k] = fmaxf(0, fminf(1.8f, bright.score[k] - .18f));
    }

    filter_rows(values, filtered, 2, LANE, 4.);

    for (int k = 0; k < CELLS; k++) {
        int j = (int)lrint(2 * dot2(r->way->normal, delta(k)) + 60);

        if (j >= 0 && j < LANE)
            for (int t = 0; t < 2; t++)
                b->votes[t][k] = filtered[t * LANE + j];
    }
}

static Prediction predict(const Reading *readings, int i, const Ballot *ballot, const Tree *tree) {
    void *mark = checkpoint();
    Prediction out = {0};
    const Section *s = readings[i].way;
    Indices neighbors = around(tree, s->center, 1200);

    qsort(neighbors.ids, (size_t)neighbors.n, sizeof(int), integer_order);
    float total[2][CELLS] = {{0}};
    double xx = 0, xy = 0, yy = 0, sum = 0;
    double *weights = temporary((size_t)neighbors.n, sizeof(double));

    for (int j = 0; j < neighbors.n;) {
        int k = j;
        int64_t key = readings[neighbors.ids[j]].way->key;
        double mass = 0;

        while (k < neighbors.n && readings[neighbors.ids[k]].way->key == key) {
            double d = len2(sub(readings[neighbors.ids[k]].way->center, s->center));

            weights[k] = exp(-.5 * d / (564. * 564.)) + 2 * exp(-.5 * d / (115. * 115.));
            mass += weights[k++];
        }

        if (key != s->key) {
            out.ways++;

            for (int t = j; t < k; t++) {
                int idx = neighbors.ids[t];
                double w = weights[t] / fmax(1., mass / 2.25);
                Point normal = readings[idx].way->normal;
                double parallel = dot2(normal, s->normal);

                out.parallel += w * parallel * parallel;
                xx += w * normal.x * normal.x;
                xy += w * normal.x * normal.y;
                yy += w * normal.y * normal.y;
                sum += w;

                for (int channel = 0; channel < 2; channel++)
                    for (int v = 0; v < CELLS; v++)
                        total[channel][v] += ballot[idx].votes[channel][v] * (float)w;
            }
        }

        j = k;
    }

    out.spread = .5 * (xx + yy - hypot(xx - yy, 2 * xy)) / fmax(.001, sum);

    for (int channel = 0; channel < 2; channel++) {
        const float *v = total[channel];
        int best = 0;

        for (int k = 1; k < CELLS; k++)
            if (v[k] > v[best])
                best = k;

        double mass = 0, rival = 0;
        Point estimate = {0}, center = delta(best);
        double b = nearbyint(dot2(s->normal, center) * 2 + 60);

        for (int k = 0; k < CELLS; k++) {
            Point d = delta(k);

            if (len2(sub(d, center)) <= 36) {
                double w = fmax(0, v[k] - .9 * v[best]);

                estimate = add(estimate, mul(d, w));
                mass += w;
            }

            if (fabs(nearbyint(dot2(s->normal, d) * 2 + 60) - b) > 15)
                rival = fmax(rival, v[k]);
        }

        out.prediction[channel] = dot2(estimate, s->normal) / fmax(1e-8, mass);
        out.margin[channel] = (v[best] - rival) / fmax(.001, v[best]);
    }

    rewind_work(mark);

    return out;
}

static double extract(const Ridge *s, double prediction) {
    if (!isfinite(prediction))
        return NAN;

    int pos = -1;
    double best = -100;

    for (int i = 0; i < LANE; i++) {
        float b = s->score[i];

        if (b <= .4f)
            continue;

        bool peak = true;

        for (int j = imax(0, i - 4); j <= imin(LANE - 1, i + 4); j++)
            if (s->score[j] > b) {
                peak = false;
                break;
            }

        if (!peak)
            continue;

        double d = ((i - 60) * .5 - prediction) / 4;
        double merit = b / (1 + d * d);

        if (merit > best) {
            pos = i;
            best = merit;
        }
    }

    if (pos < 1 || pos >= LANE - 1 || s->score[pos] <= .46f || s->continuity[pos] <= -.2f)
        return NAN;

    double a = s->score[pos - 1], b = s->score[pos], c = s->score[pos + 1];
    double x = clamp(.5 * (c - a) / fmax(.0001, 2 * b - a - c), -.8, .8);
    double value = .5 * (pos - 60 + x);

    return fabs(value - prediction) < 5 ? value : NAN;
}

typedef struct {
    double position[3][2];
} Estimates;

static Estimates centers(const Ridge *s, const Prediction *prediction, double reference) {
    Estimates out;

    for (int j = 0; j < 2; j++) {
        double p = prediction->prediction[j], diff = p - reference;
        double guesses[] = {p, reference + diff / (2 + diff * diff / 16), reference};

        for (int k = 0; k < 3; k++)
            out.position[k][j] = prediction->margin[j] > .05 ? extract(s, guesses[k]) : NAN;
    }

    return out;
}

static double agree(double x, double y) {
    return fabs(x - y) < 1.5 ? .5 * (x + y) : NAN;
}

static void restore(double dest[3], const Estimates *a, const Estimates *b) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 2 && !isfinite(dest[i]); j++)
            dest[i] = agree(a->position[i][j], b->position[i][j]);
}

static double middle(double x, double y, double z) {
    return x + y + z - fmin(x, fmin(y, z)) - fmax(x, fmax(y, z));
}

static double spread(const Profile *p, bool whole, double *avg) {
    double a = 0, b = 0;
    int lo = whole ? 0 : 80, n = whole ? WIDE_LANE : LANE;

    for (int j = 0; j < 3; j++)
        for (int i = 0; i < n; i++) {
            double v = p->rows[j][i + lo];
            a += v;
            b += v * v;
        }

    a /= 3 * n;
    if (avg)
        *avg = a;

    return sqrt(fmax(0, b / (3 * n) - a * a));
}

static void widths(const Profile *p, int sign, double score[3][LANE]) {
    float smooth[3][WIDE_LANE];

    for (int j = 0; j < 3; j++) {
        int distance = 6 + 2 * j, shift = 2 * distance;

        filter_rows(&p->rows[0][0], &smooth[0][0], 3, WIDE_LANE, distance * .5);

        for (int x = 0; x < LANE; x++) {
            double sum = 0, smallest = INFINITY;
            int i = x + 80;

            for (int row = 0; row < 3; row++) {
                const float *v = smooth[row];
                double value =
                    fmin((double)sign * (v[i] - v[i - shift]), (double)sign * (v[i] - v[i + shift]));

                sum += value;
                smallest = fmin(smallest, value);
            }

            score[j][x] = .5 * (sum / 3 + smallest);
        }
    }
}

static bool lane_stats(const Profile *p, double raw, Reading *r) {
    double light[3][LANE], dark[3][LANE], score[LANE];

    widths(p, 1, light);
    widths(p, -1, dark);
    bool isolated = false;

    for (int pass = 0; pass < 2; pass++) {
        int top = 0;

        for (int i = 0; i < LANE; i++) {
            double v[3];

            for (int j = 0; j < 3; j++)
                v[j] = pass ? fmax(light[j][i], dark[j][i]) : light[j][i];

            score[i] = middle(v[0], v[1], v[2]);
            if (score[i] > score[top])
                top = i;
        }

        int k = imax(1, imin(LANE - 2, top));
        double b = score[k], other = -INFINITY;

        for (int i = 0; i < LANE; i++)
            if (abs(i - k) > (pass ? 12 : 10))
                other = fmax(other, score[i]);

        double subpixel = clamp(.5 * (score[k + 1] - score[k - 1]) /
                                    fmax(pass ? 1e-7 : .001, 2 * b - score[k - 1] - score[k + 1]),
                                -.5, .5);
        double axis = .5 * (top - 60 + subpixel);

        if (pass)
            isolated = b > fmax(8, .8 * spread(p, false, NULL)) && other < .6 * b && top > 4 &&
                       top < 116 && fabs(raw - axis) < 2;
        else if (r) {
            r->axis = axis;
            r->strength = b;
            r->runner = other;
            r->edge = fmax(0, abs(top - 60) - 54);
        }
    }

    return isolated;
}

static double measure_lane(const Profile *p, Prediction v, double optical, Reading *reading) {
    double answer[3] = {NAN, NAN, NAN};

    if (v.parallel > 1.5 && v.spread > .08 && v.ways >= 3) {
        Ridge line = scaled(p, 1., 1, false);
        Estimates peaks = centers(&line, &v, optical), dark[4];
        const double widths_table[] = {.75, 1., 1.35, 1.8, 2.4, 3.2, 4.2, 5.6};

        for (int q = 0; q < 4; q++) {
            line = scaled(p, widths_table[q], -1, false);
            dark[q] = centers(&line, &v, optical);
        }

        const int pairs[] = {1, 0, 2};

        for (int k = 0; k < 3; k++) {
            for (int j = 0; j < 2; j++) {
                double t = peaks.position[k][j];

                for (int l = 0; l < 3 && !isfinite(t); l++) {
                    int q = pairs[l];

                    t = agree(dark[q].position[k][j], dark[q + 1].position[k][j]);
                }

                if (isfinite(t)) {
                    answer[k] = t;
                    break;
                }
            }
        }

        int needed = isfinite(optical) ? 3 : 1;

        for (int sign = 1; sign >= -1; sign -= 2) {
            Estimates last = {0};

            for (int q = 0; q < 8; q++) {
                bool done = true;

                for (int k = 0; k < needed; k++)
                    if (!isfinite(answer[k]))
                        done = false;

                if (done)
                    break;

                line = scaled(p, widths_table[q], sign, true);
                Estimates current = centers(&line, &v, optical);

                if (q)
                    restore(answer, &last, &current);

                last = current;
            }
        }
    }

    bool fixed = lane_stats(p, answer[0], reading);

    if (reading && isfinite(answer[0])) {
        long pos = lrint(2 * answer[0]) + 60;

        if (pos >= 0 && pos < LANE && fabs(p->line[pos]) > 1.5 && fabs(answer[0] - v.prediction[0]) < 2)
            fixed = true;
    }

    double visual = isfinite(answer[1]) ? answer[1] : answer[2];

    return fixed || !isfinite(visual) ? answer[0] : visual;
}

static double dehaze(Reading *r, Prediction prediction) {
    Profile p = {0};
    float a[3][WIDE_LANE], b[3][WIDE_LANE];
    double result[2];

    for (int k = 0; k < 2; k++) {
        filter_rows(&r->view->rows[0][0], &a[0][0], 3, WIDE_LANE, k ? 6 : 3);
        filter_rows(&r->view->rows[0][0], &b[0][0], 3, WIDE_LANE, k ? 16 : 12);

        for (int j = 0; j < 3; j++)
            for (int i = 0; i < WIDE_LANE; i++)
                p.rows[j][i] = r->view->rows[j][i] + a[j][i] - b[j][i];

        result[k] = measure_lane(&p, prediction, r->optical, NULL);
    }

    return agree(result[0], result[1]);
}

typedef struct {
    Reading *v;
    int n, chunks;
    Ballot *votes;
    Tree *tree;
    double high, low;
} ProfileWork;

static void measure_chunk(int index, void *arg) {
    ProfileWork *w = arg;
    int stride = w->chunks;

    for (int i = index; i < w->n; i += stride) {
        Prediction p = predict(w->v, i, w->votes, w->tree);
        Reading *r = w->v + i;

        r->offset = measure_lane(r->view, p, r->optical, r);
        if (!isfinite(r->offset) && r->mean > w->high && r->deviation < w->low)
            r->offset = dehaze(r, p);
    }
}

void road_centers(Reading *v, int n, Tree *tree) {
    if (!n)
        return;

    Ballot *votes = temporary((size_t)n, sizeof(Ballot));
    double *means = temporary((size_t)n, sizeof(double)), *sigma = temporary((size_t)n, sizeof(double));

#pragma omp parallel for num_threads(parallelism()) schedule(static)

    for (int i = 0; i < n; i++) {
        vote(v + i, votes + i);
        sigma[i] = v[i].deviation = spread(v[i].view, true, &v[i].mean);
        means[i] = v[i].mean;
    }

    double typical = percentile(means, n, .5), low = percentile(sigma, n, .5) / 2;

    for (int i = 0; i < n; i++)
        means[i] = fabs(v[i].mean - typical);

    double high = typical + percentile(means, n, .5);

    ProfileWork work = {v, n, imin(n, parallelism() * 4), votes, tree, high, low};

    parallel_for(work.chunks, measure_chunk, &work);
    discard(votes);
    discard(means);
    discard(sigma);
}
