#include "road.h"
#include <stdio.h>
#include <stdlib.h>

static double optical_shift(const Tree *tree, const Matches *matches, const Section *way) {
    Neighbour q[64];
    int n = nearest(tree, way->center, 64, q);
    Point sample[64];
    double x[64], y[64], resid[64];
    int used = 0;

    for (int i = 0; i < n; i++) {
        if (q[i].distance < 25 || q[i].distance >= 240)
            continue;

        Point v = mul(matches->a[q[i].i].d, 10.);

        x[used] = v.x;
        y[used] = v.y;
        sample[used++] = v;
    }

    if (used < 10)
        return NAN;

    Point m = pt(percentile(x, used, .5), percentile(y, used, .5));

    for (int i = 0; i < used; i++)
        resid[i] = length(sub(sample[i], m));

    return percentile(resid, used, .5) < 2 ? dot2(m, way->normal) : NAN;
}

static double companion(const Readings *raw, const Section *s, const Tree *index) {
    Indices group = around(index, s->center, 10.5);
    double distance = INFINITY, side = NAN;

    for (int k = 0; k < group.n; k++) {
        const Section *v = raw->obs[group.ids[k]].way;

        if (v->key == s->key || fabs(dot2(v->normal, s->normal)) <= .996)
            continue;

        Point d = sub(v->center, s->center);
        double across = dot2(d, s->normal) * 10;

        if (fabs(across) >= 12 && fabs(across) <= 35 && len2(d) < distance) {
            distance = len2(d);
            side = across;
        }
    }

    discard(group.ids);

    return side;
}

static Tree *match_tree(const Matches *m) {
    Point *list = temporary((size_t)m->n, sizeof(Point));

    for (int i = 0; i < m->n; i++)
        list[i] = m->a[i].p;

    return tree_build(list, m->n);
}

RoadTest *survey(const Frame *f, Readings raw, const Matches *photography, const Tree *ground) {
    int n = raw.measured;
    Reading *samples = temporary((size_t)n, sizeof(Reading));
    Point *all = temporary((size_t)raw.n, sizeof(Point)), *centers = temporary((size_t)n, sizeof(Point));

    for (int i = 0; i < raw.n; i++)
        all[i] = raw.obs[i].way->center;

    Tree *index = tree_build(all, raw.n), *images = match_tree(photography),
         *controls = match_tree(&f->controls);
    int used = 0;

    for (int i = 0; i < raw.n; i++) {
        const Observation *o = raw.obs + i;

        if (!o->profile)
            continue;

        if (o->way->key % 5 != 0)
            reject("a training road entered the audit");

        Reading *r = samples + used;

        centers[used++] = o->way->center;
        r->way = o->way;
        r->view = o->profile;
        r->optical = optical_shift(images, photography, o->way);
        r->relative = companion(&raw, o->way, index);
    }

    Tree *tree = tree_build(centers, n);

    road_centers(samples, n, tree);
    choose_lane(samples, n, tree);
    RoadTest *out = temporary(1, sizeof(RoadTest));

    out->n = n;
    out->way = temporary((size_t)n, sizeof(int64_t));
    out->world = temporary((size_t)n, sizeof(Point));
    out->sensor = temporary((size_t)n, sizeof(Point));
    out->normal = temporary((size_t)n, sizeof(Point));
    out->error = temporary((size_t)n, sizeof(double));
    out->shown = temporary((size_t)n, sizeof(bool));
    out->clear = temporary((size_t)n, sizeof(bool));
    double *values = temporary((size_t)n, sizeof(double));

    for (int i = 0; i < n; i++) {
        const Section *s = samples[i].way;
        Neighbour near;
        bool close = nearest(controls, s->center, 1, &near) > 0 && near.distance < 170;
        Point world = project(f->ground, s->center);

        // Half the diagonal of a block reaches every point inside it.
        out->shown[i] = nearest(ground, s->center, 1, &near) > 0 && near.distance <= PATCH * M_SQRT1_2;
        out->clear[i] = samples[i].strength > CLEAR_ROAD;
        out->way[i] = s->key;
        out->world[i] = world;
        out->normal[i] = s->normal;
        out->sensor[i] = sensor(f, s->center);
        const double *b = f->ground.v;
        double x = s->normal.x, y = s->normal.y;
        double scale = hypot(x * b[0] + y * b[1], x * b[3] + y * b[4]) / 10 / cosh(world.y / EARTH);

        out->error[i] = close ? fabs(samples[i].offset) * scale : NAN;
        if (isfinite(out->error[i]))
            values[out->valid++] = out->error[i];
    }

    // Only the reference decides whether there are roads to test. Those that it
    // holds in the exposure have to show on the film.
    if (n >= 30 && out->valid < 30)
        reject("too few native road observations");

    if (out->valid)
        quantiles(values, out->valid, out->scores);

    out->image_index = tree_build(out->sensor, n);
    out->world_index = tree_build(out->world, n);
    log_line("%s measured %d roads, median %.3f m, p80 %.3f m", f->film->id, out->valid, out->scores[0],
             out->scores[1]);

    return out;
}

Accuracy accuracy(double *values, int n) {
    double q[3];

    quantiles(values, n, q);

    return (Accuracy){n, q[0], q[1], q[0] <= 5 && q[1] <= 10};
}

// Judge the measured roads of a place. A road rebuilt beside its old course
// is off everywhere along it, so its readings are not independent. Take no
// more of them than of all the other roads together, evenly along the road.
// With fewer than ten readings left, there is no verdict and n is zero.
Accuracy road_accuracy(const RoadTest *test, int *ids, int n) {
    int first = 0, longest = 0;

    if (n)
        qsort(ids, (size_t)n, sizeof(int), integer_order);

    for (int i = 0, start = 0; i < n; i++) {
        if (test->way[ids[i]] != test->way[ids[start]])
            start = i;

        if (i - start + 1 > longest) {
            longest = i - start + 1;
            first = start;
        }
    }

    int others = n - longest, kept = imin(longest, others), used = 0;

    if (others + kept < 10)
        return (Accuracy){.within = true}

        ;

    void *mark = checkpoint();
    double *values = temporary((size_t)n, sizeof(double));

    for (int i = 0; i < n; i++) {
        int k = i - first;

        if (k < 0 || k >= longest || k * kept / longest != (k + 1) * kept / longest)
            values[used++] = test->error[ids[i]];
    }

    Accuracy result = accuracy(values, used);

    rewind_work(mark);

    return result;
}

// The film shows a faint road too weakly to tell it from a track or a row of
// trees beside it. So an area with nothing but faint roads has no verdict.
bool check_streets(const RoadTest *test, Point center, Accuracy *errors) {
    void *mark = checkpoint();
    Indices block = around(test->image_index, center, AREA_RADIUS);
    int n = 0, total = block.n;
    bool clear = false;
    double xx = 0, yy = 0, xy = 0, nearest_dist = INFINITY;

    for (int k = 0; k < total; k++) {
        int i = block.ids[k];

        if (!isfinite(test->error[i]))
            continue;

        Point p = test->normal[i];

        xx += p.x * p.x;
        xy += p.x * p.y;
        yy += p.y * p.y;
        clear |= test->clear[i];
        block.ids[n++] = i;
        nearest_dist = fmin(nearest_dist, length(sub(test->sensor[i], center)));
    }

    *errors = road_accuracy(test, block.ids, clear ? n : 0);

    bool supported = errors->n > 0 && n * 5 >= total &&
                     .5 * (xx + yy - hypot(xx - yy, 2 * xy)) / n >= .09 && nearest_dist <= 1500;

    rewind_work(mark);

    return supported;
}

void road_scores(RoadTest *r, Scores *s) {
    s->road_count = r->valid;

    for (int i = 0; i < 3; i++)
        s->roads[i] = r->scores[i];
}
