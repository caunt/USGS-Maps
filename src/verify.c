#include "road.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int id;
    double y;
} Row;

static int order_y(const void *a, const void *b) {
    const Row *p = a, *q = b;

    return (p->y > q->y) - (p->y < q->y);
}

static int max_index(const double *a) {
    int k = 0;

    for (int i = 1; i < BINS; i++)
        if (a[i] > a[k])
            k = i;

    return k;
}

// Check a coherent shift of the entire area even if a few individual
// landmarks agree. Both halves are drawn from independent image blocks.
static bool local_peak(const Evidence *e, const Indices *group, Point *value) {
    if (group->n < 10)
        return false;

    Row *rows = temporary((size_t)group->n, sizeof(Row));
    double mean[BINS] = {0};

    for (int i = 0; i < group->n; i++) {
        int k = group->ids[i];

        rows[i] = (Row){k, e->p[k].y};
        const float *s = e->score + (size_t)k * BINS;

        for (int j = 0; j < BINS; j++)
            mean[j] += s[j];
    }

    for (int j = 0; j < BINS; j++)
        mean[j] /= group->n;

    int peak = max_index(mean), x = peak % SIDE, y = peak / SIDE;
    double sum = 0, power = 0;

    for (int i = 0; i < group->n; i++) {
        const float *s = e->score + (size_t)rows[i].id * BINS;
        double difference = s[peak] - s[CENTER];

        sum += difference;
        power += difference * difference;
    }

    double avg = sum / group->n;
    double z = avg * sqrt(group->n) / fmax(1e-5, sqrt(fmax(0, power / group->n - avg * avg)));
    bool repeated = hypot(x - 10, y - 10) > 1.5;

    if (repeated && z < 2.58) {
        qsort(rows, (size_t)group->n, sizeof(Row), order_y);

        for (int h = 0; h < 2; h++) {
            double scores[BINS] = {0};
            int half = (group->n + 1) / 2;

            for (int i = h ? half : 0; i < (h ? group->n : half); i++) {
                const float *s = e->score + (size_t)rows[i].id * BINS;

                for (int j = 0; j < BINS; j++)
                    scores[j] += s[j];
            }

            if (max_index(scores) != peak)
                repeated = false;
        }
    }

    discard(rows);
    if (z < 2.58 && !repeated)
        return false;

    *value = pt(x - 10, y - 10);
    if (x > 0 && x < SIDE - 1 && y > 0 && y < SIDE - 1) {
        const double *m = mean + peak;
        double a = 2 * m[0] - m[-1] - m[1], b = 2 * m[0] - m[-SIDE] - m[SIDE];
        double c = .25 * (m[1 - SIDE] + m[SIDE - 1] - m[-1 - SIDE] - m[SIDE + 1]);

        if (.5 * (a + b - hypot(a - b, 2 * c)) > .0001) {
            double det = a * b - c * c, dx = .5 * (m[1] - m[-1]), dy = .5 * (m[SIDE] - m[-SIDE]);
            Point q = pt((b * dx - c * dy) / det, (a * dy - c * dx) / det);

            if (fabs(q.x) < .9 && fabs(q.y) < .9)
                *value = add(*value, q);
        }
    }

    return true;
}

static bool image_support(const Evidence *e, const int *valid, Indices region, Point center) {
    int n = region.n;

    if (n < 10)
        return false;

    double *errors = temporary((size_t)n, sizeof(double));
    double sx = 0, sy = 0, xx = 0, xy = 0, yy = 0, closest = INFINITY;
    unsigned quadrants = 0;

    for (int i = 0; i < n; i++) {
        int j = valid[region.ids[i]];
        Point p = sub(e->observed[j], center);

        quadrants |= 1U << ((p.x > 0) * 2 + (p.y > 0));
        sx += p.x;
        sy += p.y;
        xx += p.x * p.x;
        yy += p.y * p.y;
        xy += p.x * p.y;
        closest = fmin(closest, length(p));
        errors[i] = e->err[j];
    }

    xx -= sx * sx / n;
    yy -= sy * sy / n;
    xy -= sx * sy / n;
    bool spread = .5 * (xx + yy - hypot(xx - yy, 2 * xy)) / (n - 1) >= 300. * 300. && closest <= 1500.;

    if (spread)
        limits(errors, n, "image area");

    return spread && __builtin_popcount(quadrants) >= 3;
}

static void check_cells(const Frame *f, Areas areas, Evidence *e, const RoadTest *roads_data,
                        Scores *scores) {
    void *mark = checkpoint();
    Point *matches = temporary((size_t)e->count, sizeof(Point));
    int *index = temporary((size_t)e->count, sizeof(int));
    double *errors = temporary((size_t)e->count, sizeof(double));
    int n = 0;

    for (int i = 0; i < e->count; i++)
        if (e->good[i]) {
            index[n] = i;
            matches[n] = e->observed[i];
            errors[n++] = e->err[i];
        }

    if (n < 30)
        reject("insufficient verified landmarks");

    scores->image_count = n;
    quantiles(errors, n, scores->image);
    Tree *blocks = tree_build(e->p, e->count), *observations = tree_build(matches, n);

    for (int k = 0; k < areas.n; k++) {
        void *point = checkpoint();
        Point center = areas.centers[k];
        Indices nearby = around(observations, center, 2100);
        bool picture = image_support(e, index, nearby, center);
        bool road = check_streets(roads_data, center);

        if (!picture && !road)
            reject("%s area %d lacks independent support", f->film->id, k);

        Indices patches_here = around(blocks, center, 2100);
        Point motion = {0};

        if (local_peak(e, &patches_here, &motion)) {
            if (!nearby.n)
                reject("%s area %d has no independent local support", f->film->id, k);

            double *local = temporary((size_t)nearby.n, sizeof(double));

            for (int j = 0; j < nearby.n; j++) {
                Point p = e->xy[index[nearby.ids[j]]];

                local[j] = residual(f, p, add(p, motion));
            }

            limits(local, nearby.n, "local image shift");
        }

        scores->cells++;
        rewind_work(point);
    }

    rewind_work(mark);
}

void verify_map(const Frame *f, Frame *windows, int count, Areas areas, Map *result, RoadData *lines) {
    size_t capacity = 0;
    int w = f->w / PATCH, h = f->h / PATCH;

    for (int i = 0; i < w; i++)
        for (int j = 0; j < h; j++)
            capacity += reserved(i, j);

    Point *p = temporary((size_t)f->controls.n, sizeof(Point));

    for (int i = 0; i < f->controls.n; i++)
        p[i] = f->controls.a[i].p;

    Tree *controls = tree_build(p, f->controls.n);

    for (int pass = 0; pass < 2; pass++) {
        void *phase = checkpoint();
        Matches context = {0};
        Evidence evidence[3] = {0};

        for (int j = 0; j < 3; j++) {
            Evidence *e = evidence + j;

            e->p = temporary(capacity, sizeof(Point));
            e->xy = temporary(capacity, sizeof(Point));
            e->observed = temporary(capacity, sizeof(Point));
            e->err = temporary(capacity, sizeof(double));
            e->score = temporary(capacity, BINS * sizeof(float));
            e->good = temporary(capacity, sizeof(bool));
        }

        for (int i = 0; i < count; i++) {
            Frame *part = windows + i;
            bool reload = !part->reference.p;

            if (reload)
                part->reference = esri(part, 1.);

            image_checks(part, controls, evidence, &context);
            if (reload) {
                discard(part->reference.p);
                part->reference = (Image){0};
            }
        }

        RoadTest *test = survey(f, lines, &context);
        Scores *scores = result->checks + pass * 3;

        check_places(f, result, test, scores, pass);

        for (int j = 0; j < 3; j++) {
            road_scores(test, scores + j);
            scores[j].supported = scores->supported;
            check_cells(f, areas, evidence + j, test, scores + j);
            if (scores[j].cells != areas.n)
                reject("incomplete validation");

            log_line("%s pass %d check %d: %d areas, %d image checks, median %.3f m p80 %.3f m",
                     f->film->id, pass + 1, j + 1, areas.n, scores[j].image_count, scores[j].image[0],
                     scores[j].image[1]);
        }

        rewind_work(phase);
    }
}
