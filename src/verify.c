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

static bool image_support(const Observations *e, const int *valid, Indices region, Point center) {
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
        limits(errors, n, "image area", center);

    return spread && __builtin_popcount(quadrants) >= 3;
}

static int observations_in(const Evidence *e, int pass, int *index, Point *matches) {
    const Observations *data = e->pass + pass;
    int n = 0;

    for (int i = 0; i < e->count; i++)
        if (data->good[i]) {
            index[n] = i;
            matches[n++] = data->observed[i];
        }

    return n;
}

static void check_cells(const Frame *f, Areas areas, const Evidence *e, int pass,
                        const RoadTest *roads_data, Scores *scores) {
    const Observations *data = &e->pass[pass];
    void *mark = checkpoint();
    Point *matches = temporary((size_t)e->count, sizeof(Point));
    int *index = temporary((size_t)e->count, sizeof(int));
    double *errors = temporary((size_t)e->count, sizeof(double));
    int n = observations_in(e, pass, index, matches);

    for (int i = 0; i < n; i++)
        errors[i] = data->err[index[i]];

    if (n < 30)
        reject("insufficient verified landmarks");

    scores->image_count = n;
    quantiles(errors, n, scores->image);
    Tree *blocks = tree_build(e->p, e->count), *observations = tree_build(matches, n);

    for (int k = 0; k < areas.n; k++) {
        void *point = checkpoint();
        Point center = areas.centers[k];
        Indices nearby = around(observations, center, AREA_RADIUS);
        bool picture = image_support(data, index, nearby, center);
        bool road = check_streets(roads_data, center);

        if (!picture && !road)
            reject("%s area %d lacks independent support", f->film->id, k);

        Indices patches_here = around(blocks, center, AREA_RADIUS);
        Point motion = {0};

        if (local_peak(e, &patches_here, &motion)) {
            if (!nearby.n)
                reject("%s area %d has no independent local support", f->film->id, k);

            double *local = temporary((size_t)nearby.n, sizeof(double));

            for (int j = 0; j < nearby.n; j++) {
                Point p = e->xy[index[nearby.ids[j]]];

                local[j] = residual(f, p, add(p, motion));
            }

            limits(local, nearby.n, "local image shift", center);
        }

        scores->cells++;
        rewind_work(point);
    }

    rewind_work(mark);
}

typedef struct {
    Frame *part;
    Tree *controls;
    Evidence groups[3];
    Matches context[2];
    size_t capacity;
    Areas areas;
    int *owner;
} Sample;

// Enclose every possible observation from this core, including the
// displacement search and both interpolated camera grids. A homography
// with no pole in a rectangle has its extrema at the corners.
Bounds observation_bounds(const Frame *frame, double padding) {
    Bounds b = frame->core;
    const Camera *c = &frame->camera;
    const double *m = c->camera.v, *box = c->bounds;
    double x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY;

    for (int i = 0; i < 4; i++) {
        Point p = pt((i & 1) ? b.right + padding : b.left - padding,
                     (i & 2) ? b.bottom + padding : b.top - padding);

        p = mul(add(p, pt(.5, .5)), .25);
        if (!(m[6] * p.x + m[7] * p.y + m[8] > 0)) {
            return (Bounds){-INFINITY, -INFINITY, INFINITY, INFINITY};
        }

        Point u = project(c->camera, p);
        double sign = c->flip ? -1. : 1.;
        double a = sign * atan((2 * u.x / c->span.x - 1.) * tan(c->theta));
        double v = sign * (u.y / c->span.y - .5) / cos(.7 * c->theta);

        x0 = fmin(x0, a);
        x1 = fmax(x1, a);
        y0 = fmin(y0, v);
        y1 = fmax(y1, v);
    }

    // The vertical coordinate includes cos(angle). Its maximum can
    // occur between corners, so include the full range up to one.
    double low = cos(fmax(fabs(x0), fabs(x1)));
    double cx = (box[0] + box[2]) * .5, cy = (box[1] + box[3]) * .5;
    double dx = (box[2] - box[0]) / (2 * c->theta), dy = box[3] - box[1];

    return (Bounds){(cx + dx * x0) * frame->scale.x, (cy + dy * fmin(y0, low * y0)) * frame->scale.y,
                    (cx + dx * x1) * frame->scale.x, (cy + dy * fmax(y1, low * y1)) * frame->scale.y};
}

static double grid_limit(Grid g) {
    double bound = 0;

    if (g.v)
        for (size_t i = 0; i < area(g.w, g.h); i++)
            bound = fmax(bound, fmax(fabs(g.v[i].x), fabs(g.v[i].y)));

    return bound;
}

// A failed image precision check is final even when a road is available.
// Only run it early if no other window can supply any point in the circle.
// All cells still go through the full photo and road checks before publication.
static void check_interior(const Sample *w, int job) {
    void *mark = checkpoint();
    const Evidence *e = w->groups;
    const Observations *data = e->pass;
    int *index = temporary(e->count, sizeof(int));
    Point *matches = temporary(e->count, sizeof(Point));
    int n = observations_in(e, 0, index, matches);
    Tree *tree = tree_build(matches, n);

    for (int i = 0; i < w->areas.n; i++)
        if (w->owner[i] == job) {
            void *point = checkpoint();
            Point center = w->areas.centers[i];
            image_support(data, index, around(tree, center, AREA_RADIUS), center);
            rewind_work(point);
        }

    rewind_work(mark);
}

static void sample_frame(int i, void *arg) {
    Sample *w = (Sample *)arg + i;

    bool reload = !w->part->reference.p;

    if (reload)
        w->part->reference = esri(w->part, 1.);

    image_checks(w->part, w->controls, w->groups, w->context);
    if (w->owner)
        check_interior(w, i);

    if (reload) {
        discard(w->part->reference.p);
        w->part->reference = (Image){0};
    }
}

static void gather(Evidence *all, const Evidence *s, size_t count) {
    size_t a = all->count, n = s->count;

    if (n > count)
        reject("verification capacity");

    memmove(all->p + a, s->p, n * sizeof(Point));
    memmove(all->xy + a, s->xy, n * sizeof(Point));
    memmove(all->score + a * BINS, s->score, n * BINS * sizeof(float));

    for (int j = 0; j < 2; j++) {
        memmove(all->pass[j].good + a, s->pass[j].good, n * sizeof(bool));
        memmove(all->pass[j].err + a, s->pass[j].err, n * sizeof(double));
        memmove(all->pass[j].observed + a, s->pass[j].observed, n * sizeof(Point));
    }

    all->count += s->count;
}

void verify_map(const Frame *f, Frame *windows, int count, Areas areas, Map *result, RoadData *lines) {
    size_t capacity = 0;
    int w = f->w / PATCH, h = f->h / PATCH;

    for (int i = 0; i < w; i++)
        for (int j = 0; j < h; j++)
            capacity += reserved(i, j);

    Point *positions = temporary((size_t)f->controls.n, sizeof(Point));

    for (int i = 0; i < f->controls.n; i++)
        positions[i] = f->controls.a[i].p;

    Tree *controls = tree_build(positions, f->controls.n);
    void *start = checkpoint();

    // Both passes use the final camera and the same held-out pixels. Prepare
    // the scores once per window, then estimate and check each pass separately.
    Matches context[2] = {0};
    Evidence evidence[3];

    for (int j = 0; j < 3; j++)
        evidence[j] = new_evidence(capacity);

    // A reserved centre belongs to exactly one core. Give each worker
    // disjoint storage, then compact valid observations in camera order.
    Sample *jobs = temporary(count, sizeof(Sample));
    size_t offset = 0;

    for (int i = 0; i < count; i++) {
        Sample *job = jobs + i;

        job->part = windows + i;
        job->controls = controls;
        Bounds core = job->part->core;

        for (int y = 0; y < job->part->h / PATCH; y++)
            for (int x = 0; x < job->part->w / PATCH; x++) {
                Point pos = add(job->part->origin, pt(x * PATCH + 11.5, y * PATCH + 11.5));
                if (pos.x >= core.left && pos.x < core.right && pos.y >= core.top && pos.y < core.bottom)
                    job->capacity += reserved(x, y);
            }

        if (offset + job->capacity > capacity)
            reject("invalid bounds");

        for (int j = 0; j < 3; j++) {
            Evidence *q = job->groups + j;

            *q = evidence[j];
            q->p += offset;
            q->xy += offset;
            q->score += offset * BINS;

            for (int pass = 0; pass < 2; pass++) {
                q->pass[pass].good += offset;
                q->pass[pass].observed += offset;
                q->pass[pass].err += offset;
            }
        }

        offset += job->capacity;
    }

    if (offset != capacity)
        reject("incomplete verification partition");

    if (count > parallelism()) {
        double padding = SIDE / 2 + 1 + grid_limit(f->camera.grid) + grid_limit(f->camera.base);
        int *owner = temporary(areas.n, sizeof(int));

        for (int k = 0; k < areas.n; k++)
            owner[k] = -1;

        for (int i = 0; i < count; i++) {
            Bounds b = observation_bounds(windows + i, padding);

            jobs[i].owner = owner;
            jobs[i].areas = areas;

            for (int k = 0; k < areas.n; k++) {
                Point p = areas.centers[k];

                if (p.x >= b.left - AREA_RADIUS && p.x <= b.right + AREA_RADIUS &&
                    p.y >= b.top - AREA_RADIUS && p.y <= b.bottom + AREA_RADIUS)
                    owner[k] = owner[k] == -1 ? i : -2;
            }
        }
    }

    parallel_for(count, sample_frame, jobs);

    for (int i = 0; i < count; i++) {
        Sample *job = jobs + i;

        for (int j = 0; j < 3; j++)
            gather(evidence + j, job->groups + j, job->capacity);

        for (int pidx = 0; pidx < 2; pidx++) {
            Matches m = job->context[pidx];

            for (int j = 0; j < m.n; j++)
                add_match(context + pidx, m.a[j].p, m.a[j].d);
        }

        discard(windows[i].reference.p);
        windows[i].reference = (Image){0};
    }

    Readings profiles = native_profiles(f, lines, false);

    for (int pass = 0; pass < 2; pass++) {
        void *phase = checkpoint();
        RoadTest *test = survey(f, profiles, &context[pass]);
        Scores *scores = result->checks + pass * 3;

        check_places(f, result, test, scores, pass);

        for (int j = 0; j < 3; j++) {
            road_scores(test, scores + j);
            scores[j].supported = scores->supported;
            check_cells(f, areas, evidence + j, pass, test, scores + j);
            if (scores[j].cells != areas.n)
                reject("incomplete validation");

            log_line("%s pass %d check %d: %d areas, %d image checks, median %.3f m p80 %.3f m",
                     f->film->id, pass + 1, j + 1, areas.n, scores[j].image_count, scores[j].image[0],
                     scores[j].image[1]);
        }

        rewind_work(phase);
    }

    rewind_work(start);
}
