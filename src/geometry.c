#include "vision.h"
#include <lapacke.h>
#include <stdlib.h>
#include <string.h>

static int compare_number(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;

    return (x > y) - (x < y);
}

static double ordered(const double *a, int n, double f) {
    double p = f * (n - 1);
    int k = (int)p;

    return a[k] + (p - k) * (a[imin(n - 1, k + 1)] - a[k]);
}

static void order(double *a, int n) {
    if (n <= 0)
        reject("missing measurements");

    for (int i = 0; i < n; i++)
        if (!isfinite(a[i]))
            reject("non-finite measurement");

    qsort(a, (size_t)n, sizeof *a, compare_number);
}

double percentile(double *a, int n, double f) {
    order(a, n);

    return ordered(a, n, f);
}

void quantiles(double *a, int n, double out[3]) {
    order(a, n);
    out[0] = ordered(a, n, .5);
    out[1] = ordered(a, n, .8);
    out[2] = ordered(a, n, .95);
}

void fit_linear(const double *terms, const double *rhs, const double *weight, int n, int inputs,
                int outputs, double *coeff) {
    if (n < inputs || inputs < 1 || outputs < 1)
        reject("insufficient observations for camera fit");

    double *a = temporary(area(n, inputs), sizeof(double)),
           *b = temporary(area(n, outputs), sizeof(double));
    double *s = temporary((size_t)inputs, sizeof(double));

    for (int i = 0; i < n; i++) {
        double w = weight ? weight[i] : 1;

        for (int j = 0; j < inputs; j++)
            a[i * inputs + j] = w * terms[i * inputs + j];

        for (int j = 0; j < outputs; j++)
            b[i * outputs + j] = w * rhs[i * outputs + j];
    }

    lapack_int rank = 0;

    if (LAPACKE_dgelsd(LAPACK_ROW_MAJOR, n, inputs, outputs, a, inputs, b, outputs, s, -1, &rank) != 0)
        reject("singular calibration");

    memcpy(coeff, b, area(inputs, outputs) * sizeof(double));
    discard(a);
    discard(b);
    discard(s);
}

struct Tree {
    const Point *p;
    int n;
    int order[];
};

static double coord(const Tree *t, int i, int axis) {
    Point p = t->p[t->order[i]];

    return axis ? p.y : p.x;
}

static void build(Tree *t, int lo, int hi, int axis) {
    if (hi - lo <= 1)
        return;

    int mid = lo + (hi - lo) / 2, l = lo, r = hi - 1;

    while (l < r) {
        double pivot = coord(t, l + (r - l) / 2, axis);
        int i = l, j = r;

        while (i <= j) {
            while (i <= r && coord(t, i, axis) < pivot)
                i++;

            while (j >= l && coord(t, j, axis) > pivot)
                j--;

            if (i <= j) {
                int k = t->order[i];

                t->order[i++] = t->order[j];
                t->order[j--] = k;
            }
        }

        if (mid <= j)
            r = j;
        else if (mid >= i)
            l = i;
        else
            break;
    }

    build(t, lo, mid, axis ^ 1);
    build(t, mid + 1, hi, axis ^ 1);
}

Tree *tree_build(const Point *p, int n) {
    if (n < 0)
        reject("negative point count");

    Tree *t = temporary(sizeof(Tree) + (size_t)n * sizeof(int), 1);

    t->p = p;
    t->n = n;

    for (int i = 0; i < n; i++)
        t->order[i] = i;

    build(t, 0, n, 0);

    return t;
}

typedef struct {
    Point query;
    Neighbour *near;
    Indices found;
    int count, cap;
    double radius;
} Search;

static void push_near(Search *s, int idx, double d) {
    Neighbour *a = s->near;
    int pos;

    if (s->count < s->cap) {
        pos = s->count++;

        while (pos > 0 && a[(pos - 1) / 2].distance < d) {
            a[pos] = a[(pos - 1) / 2];
            pos = (pos - 1) / 2;
        }
    } else {
        if (d >= a[0].distance)
            return;

        pos = 0;

        while (2 * pos + 1 < s->count) {
            int j = 2 * pos + 1;

            if (j + 1 < s->count && a[j + 1].distance > a[j].distance)
                j++;

            if (a[j].distance <= d)
                break;

            a[pos] = a[j];
            pos = j;
        }
    }

    a[pos] = (Neighbour){idx, d};
    if (s->count == s->cap)
        s->radius = a[0].distance;
}

static void search_tree(const Tree *t, int lo, int hi, int axis, Search *s) {
    if (hi <= lo)
        return;

    int mid = lo + (hi - lo) / 2, i = t->order[mid];
    Point diff = sub(s->query, t->p[i]);
    double d = len2(diff);

    if (d <= s->radius) {
        if (s->near)
            push_near(s, i, d);
        else {
            if (s->found.n >= s->cap) {
                s->cap = s->cap ? s->cap * 2 : 32;
                int *ids = temporary((size_t)s->cap, sizeof(int));

                if (s->found.ids)
                    memcpy(ids, s->found.ids, (size_t)s->found.n * sizeof(int));

                discard(s->found.ids);
                s->found.ids = ids;
            }

            s->found.ids[s->found.n++] = i;
        }
    }

    double delta = axis ? diff.y : diff.x;

    if (delta < 0) {
        search_tree(t, lo, mid, axis ^ 1, s);
        if (delta * delta <= s->radius)
            search_tree(t, mid + 1, hi, axis ^ 1, s);
    } else {
        search_tree(t, mid + 1, hi, axis ^ 1, s);
        if (delta * delta <= s->radius)
            search_tree(t, lo, mid, axis ^ 1, s);
    }
}

int nearest(const Tree *t, Point p, int n, Neighbour *out) {
    if (n <= 0)
        return 0;

    Search s = {.query = p, .near = out, .cap = n, .radius = INFINITY};

    search_tree(t, 0, t->n, 0, &s);

    for (int i = 0; i < s.count; i++)
        out[i].distance = sqrt(out[i].distance);

    return s.count;
}

Indices around(const Tree *t, Point p, double radius) {
    Search s = {.query = p, .radius = radius * radius};

    search_tree(t, 0, t->n, 0, &s);

    return s.found;
}

Grid new_grid(int w, int h, Point origin, double spacing) {
    if (w < 2 || h < 2 || area(w, h) > 80000000 || spacing <= 0)
        reject("invalid camera grid");

    return (Grid){
        .w = w, .h = h, .origin = origin, .gap = spacing, .v = temporary(area(w, h), sizeof(Point))};
}

void check_shape(const Grid *g, bool local) {
    if (!g->v || g->w < 2 || g->h < 2 || g->gap <= 0)
        reject("invalid camera field");

    for (int y = 0; y < g->h - 1; y++)
        for (int x = 0; x < g->w - 1; x++) {
            const Point *p = g->v + (size_t)y * g->w + x;
            Point dx[2] = {sub(p[1], p[0]), sub(p[g->w + 1], p[g->w])};
            Point dy[2] = {sub(p[g->w], p[0]), sub(p[g->w + 1], p[1])};

            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) {
                    Point a = mul(dx[i], 1 / g->gap), b = mul(dy[j], 1 / g->gap);
                    if (local && fmax(fmax(fabs(a.x), fabs(a.y)), fmax(fabs(b.x), fabs(b.y))) > .20001)
                        reject("excessive local stretch");

                    double det = (1 + a.x) * (1 + b.y) - a.y * b.x;
                    if (!(det > .5 && det < 1.65))
                        reject("fold or excessive change of scale");
                }
        }
}

static void envelope(Point *g, int w, int h, double slope) {
    for (int pass = 0; pass < 4; pass++) {
        int step = pass < 2 ? w : 1;
        int lines = pass < 2 ? w : h, n = pass < 2 ? h : w;

        for (int j = 0; j < lines; j++) {
            Point *row = g + (pass < 2 ? j : j * w);
            int stride = (pass & 1) ? -step : step;

            if (stride < 0)
                row += step * (n - 1);

            for (int i = 1; i < n; i++) {
                Point p = *row;

                row += stride;
                row->x = fmax(row->x, p.x - slope);
                row->y = fmax(row->y, p.y - slope);
            }
        }
    }
}

// A blend of valid overlapping grids can still stretch where their weights
// change. Fit the same bounded displacement field to the combined samples.
void fit_grid(Grid *g, Point *up) {
    size_t n = area(g->w, g->h);
    Point *down = temporary(n, sizeof(Point));

    for (size_t i = 0; i < n; i++) {
        if (!isfinite(up[i].x) || !isfinite(up[i].y))
            reject("invalid displacement");

        down[i] = mul(up[i], -1);
    }

    envelope(up, g->w, g->h, g->gap * .198);
    envelope(down, g->w, g->h, g->gap * .198);

    for (size_t i = 0; i < n; i++)
        g->v[i] = mul(sub(up[i], down[i]), .5);

    discard(down);
    check_shape(g, true);
}

void update_grid(Grid *g, const Point *d) {
    Point *up = temporary(area(g->w, g->h), sizeof(Point));

    for (int y = 0; y < g->h; y++)
        for (int x = 0; x < g->w; x++) {
            int i = y * g->w + x;
            Point p = add(g->origin, pt(g->gap * x, g->gap * y));

            up[i] = add(d[i], sample_grid(g, add(p, d[i])));
        }

    fit_grid(g, up);
    discard(up);
}

Point *smooth_motion(const Matches *matches, const Grid *grid, double radius) {
    if (matches->n < 30)
        reject("too few independent landmarks");

    size_t count = area(grid->w, grid->h);
    Point *out = temporary(count, sizeof(Point));
    void *before = checkpoint();
    Point *p = temporary((size_t)matches->n, sizeof(Point));

    for (int i = 0; i < matches->n; i++)
        p[i] = matches->a[i].p;

    Tree *tree = tree_build(p, matches->n);

    enum { BATCH = 512 };

    Neighbour nb[NEAREST_CONTROLS];
    int k = imin(NEAREST_CONTROLS, matches->n);
    intptr_t *ids = temporary(area(BATCH, k), sizeof(intptr_t));
    double *d = temporary(area(BATCH, k), sizeof(double));

    _Static_assert(sizeof(Match) == 4 * sizeof(double), "Point pairs must be contiguous");

    for (size_t pos = 0; pos < count; pos += BATCH) {
        int block = imin(BATCH, (int)(count - pos));

        for (int j = 0; j < block; j++) {
            int i = (int)pos + j;
            Point q = pt((i % grid->w) * grid->gap, (i / grid->w) * grid->gap);

            if (nearest(tree, q, k, nb) != k)
                reject("missing motion samples");

            for (int z = 0; z < k; z++) {
                ids[j * k + z] = nb[z].i;
                d[j * k + z] = nb[z].distance;
            }
        }

        smooth_points(out + pos, (const double *)matches->a, ids, d, (size_t)block, k, radius);
    }

    Point *tmp = temporary(count, sizeof(Point));
    double kernel[9], sum = 0;

    for (int j = -4; j <= 4; j++) {
        kernel[j + 4] = exp(-.5 * j * j);
        sum += kernel[j + 4];
    }

    for (int axis = 0; axis < 2; axis++) {
        int n = axis ? grid->w : grid->h, step = axis ? 1 : grid->w;

        for (int i = 0; i < (int)count; i++) {
            Point s = pt(0, 0);
            int u = (i / step) % n;

            for (int j = -4; j <= 4; j++) {
                int t = (u + j + 2 * n) % (2 * n);

                if (t >= n)
                    t = 2 * n - 1 - t;

                s = add(s, mul(out[i + (t - u) * step], kernel[j + 4] / sum));
            }

            tmp[i] = s;
        }

        memcpy(out, tmp, count * sizeof(Point));
    }

    rewind_work(before);

    return out;
}
