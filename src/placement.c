#include "road.h"
#include <stdlib.h>

// Mapped roads can lie metres beside the same roads on the reference picture,
// and neighbouring roads share most of that error. Read the picture alone,
// never the film, and move each line onto the road that the picture shows.
typedef struct {
    Reading *v;
    Tree *tree;
    Point *common;
    double *seen, *move;
    int n, chunks;
} Placement;

// The part of the error that all roads around share.
static Point common_error(const Placement *w, int i) {
    Indices near = around(w->tree, w->v[i].way->center, 600);
    double *weight = temporary((size_t)near.n, sizeof(double));
    int used = 0;

    qsort(near.ids, (size_t)near.n, sizeof(int), integer_order);

    for (int j = 0; j < near.n; j++)
        if (isfinite(w->seen[near.ids[j]]))
            near.ids[used++] = near.ids[j];

    for (int j = 0; j < used;) {
        int end = j + 1;

        while (end < used && w->v[near.ids[end]].way->key == w->v[near.ids[j]].way->key)
            end++;

        double limit = fmin(1, 2.25 / (end - j));

        for (; j < end; j++) {
            double d = len2(sub(w->v[near.ids[j]].way->center, w->v[i].way->center));

            weight[j] = limit * exp(-.5 * d / (300. * 300.));
        }
    }

    Point error = {0};

    for (int round = 0; round < 8 && used >= 8; round++) {
        double xx = 1, xy = 0, yy = 1, x = 0, y = 0;

        for (int j = 0; j < used; j++) {
            Point p = w->v[near.ids[j]].way->normal;
            double seen = w->seen[near.ids[j]], rest = (seen - dot2(p, error)) / 2;
            double u = weight[j] / (1 + rest * rest);

            xx += u * p.x * p.x;
            xy += u * p.x * p.y;
            yy += u * p.y * p.y;
            x += u * p.x * seen;
            y += u * p.y * seen;
        }

        double det = xx * yy - xy * xy;

        error = pt((yy * x - xy * y) / det, (xx * y - xy * x) / det);
    }

    discard(weight);
    discard(near.ids);

    return error;
}

static void share_errors(int index, void *arg) {
    Placement *w = arg;

    for (int i = index; i < w->n; i += w->chunks)
        w->common[i] = common_error(w, i);
}

// What is left along the way itself. A few readings say little about it.
static double own_error(const Placement *w, int i) {
    const Section *s = w->v[i].way;
    double center = 0, mass = 0, sum = 0, total = 0;

    for (int round = 0; round < 2; round++)
        for (int side = -1; side <= 1; side += 2)
            for (int j = side < 0 ? i : i + 1; j >= 0 && j < w->n; j += side) {
                const Section *t = w->v[j].way;
                double facing = dot2(s->normal, t->normal);

                if (t->key != s->key)
                    break;

                if (!isfinite(w->seen[j]) || fabs(facing) <= .9)
                    continue;

                double u = exp(-.5 * len2(sub(t->center, s->center)) / (20. * 20.));
                double rest = copysign(1, facing) * (w->seen[j] - dot2(t->normal, w->common[j]));

                if (round) {
                    double d = (rest - center / mass) / 1.5;

                    u /= 1 + d * d;
                    sum += u * rest;
                    total += u;
                } else {
                    center += u * rest;
                    mass += u;
                }
            }

    return mass / (mass + 1.5) * sum / total;
}

static void place_group(Section **ways, Reading *v, int n) {
    Placement w = {.v = v, .n = n, .chunks = imin(n, parallelism() * 4)};
    Point *centers = temporary((size_t)n, sizeof(Point));

    w.common = temporary((size_t)n, sizeof(Point));
    w.seen = temporary((size_t)n, sizeof(double));
    w.move = temporary((size_t)n, sizeof(double));

    for (int i = 0; i < n; i++)
        centers[i] = v[i].way->center;

    w.tree = tree_build(centers, n);
    road_centers(v, n, w.tree);

    for (int i = 0; i < n; i++)
        w.seen[i] = v[i].offset;

    parallel_for(w.chunks, share_errors, &w);

    for (int i = 0; i < n; i++)
        if (isfinite(w.seen[i]))
            w.move[i] = dot2(v[i].way->normal, w.common[i]) + own_error(&w, i);

    for (int i = 0; i < n; i++) {
        Section *s = ways[i];
        Point move = mul(s->normal, w.move[i] / 10);

        s->hidden = !isfinite(w.seen[i]);
        s->center = add(s->center, move);

        for (int j = 0; j < SLICES; j++)
            s->path[j] = add(s->path[j], move);
    }
}

void move_lines(const Frame *f, RoadData *data, const Profile *views) {
    void *mark = checkpoint();
    Reading *v = temporary((size_t)data->n, sizeof(Reading));
    Section **ways = temporary((size_t)data->n, sizeof(Section *));
    int hidden = 0;

    // Each fifth of the ways is placed alone. No held-out road tells the fit
    // where a line is, and no training road tells the check.
    for (int fold = 0; fold < 5; fold++) {
        void *start = checkpoint();
        int n = 0;

        for (int i = 0; i < data->n; i++) {
            Section *s = data->section + i;
            Point p = sub(s->center, f->origin);

            if (s->key % 5 != fold || p.x < 0 || p.y < 0 || p.x >= f->w || p.y >= f->h)
                continue;

            ways[n] = s;
            // Without other evidence a road is where the map has it.
            v[n++] = (Reading){.way = s, .view = views + i, .optical = 0};
        }

        if (n)
            place_group(ways, v, n);

        for (int i = 0; i < n; i++)
            hidden += v[i].way->hidden;

        rewind_work(start);
    }

    log_line("%s placed %d road sections, %d not seen on the map", f->film->id, data->n, hidden);
    rewind_work(mark);
}

void place_lines(const Frame *f, RoadData *data) {
    void *mark = checkpoint();

    move_lines(f, data, map_views(f, data));
    rewind_work(mark);
}
