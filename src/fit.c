#include "vision.h"
#include <string.h>

static Costs fine_match(Image target, Image photo) {
    Costs a = correlate(target, photo, 10, BASIC, false, 10);
    Costs b = correlate(target, photo, 10, FINE, false, 10);

    for (size_t k = 0; k < area(a.w, a.h) * BINS; k++)
        a.values[k] = .35f * a.values[k] + .65f * b.values[k];

    free_costs(&b);

    return a;
}

static Point *proximity(const Matches *m, const Grid *g, double *distances) {
    Point *p = temporary((size_t)m->n, sizeof(Point));

    for (int k = 0; k < m->n; k++)
        p[k] = m->a[k].p;

    Tree *index = tree_build(p, m->n);

    for (int y = 0; y < g->h; y++)
        for (int x = 0; x < g->w; x++) {
            Neighbour nearest_point;
            if (!nearest(index, pt(x * g->gap, y * g->gap), 1, &nearest_point))
                reject("no fine control");

            distances[y * g->w + x] = nearest_point.distance;
        }

    discard(index);

    return p;
}

static Matches contours(const Frame *f, Image photo, Image *film, Image *target) {
    *film = reduce_image(photo, 2);
    *target = reduce_image(f->detail, 2);
    Costs scores = correlate(f->detail, photo, 5, CONTOUR, false, 10);
    Matches ties = shifts(*film, *target, &scores, 2., true, NULL);

    free_costs(&scores);

    return ties;
}

static void refine_detail(Frame *f) {
    Grid *g = &f->camera.grid;

    if (!f->detail.p)
        f->detail = esri(f, .5);

    void *mark = checkpoint();
    Image photo = render(f, .5, true), film, target;
    Matches fine = contours(f, photo, &film, &target);

    discard(photo.p);
    Costs broad = correlate(target, film, 10, BROAD, false, 10);
    Matches anchors = shifts(film, target, &broad, 12., false, NULL);

    free_costs(&broad);

    for (int i = 0; i < fine.n; i++)
        fine.a[i].d = mul(fine.a[i].d, .5);

    double *d = temporary(area(g->w, g->h), sizeof(double));

    proximity(&fine, g, d);
    Point *delta = smooth_motion(&anchors, g, 85.), *edges = smooth_motion(&fine, g, 42.);

    for (int i = 0; i < g->w * g->h; i++) {
        double weight = 1 / (1 + pow(d[i] / 85., 4));

        delta[i] = add(delta[i], mul(sub(edges[i], delta[i]), weight));
    }

    log_line("%s matched %d fine and %d broad contours", f->film->id, fine.n, anchors.n);
    update_grid(g, delta);
    rewind_work(mark);
}

// A complete search patch with its displacement halo fits in a pair
// of 24-pixel blocks. Look for a 2.4 km neighbourhood with no complete
// patch before fitting any camera parameters.
bool needs_finer_reference(Image map) {
    enum { SPAN = 2 * PATCH, SIDE_BLOCKS = 5 };

    if (imin(map.w, map.h) < SPAN * SIDE_BLOCKS)
        return false;

    Image clear = image(map.w / SPAN, map.h / SPAN);

    for (int j = 0; j < clear.h; j++)
        for (int i = 0; i < clear.w; i++) {
            int clipped = 0;

            for (int v = 0; v < SPAN; v++) {
                const float *row = at(map, i * SPAN, j * SPAN + v);

                for (int u = 0; u < SPAN; u++)
                    clipped += row[u] <= 1;
            }

            *at(clear, i, j) = clipped ? 0.f : 1.f;
        }

    box_filter(clear, clear, SIDE_BLOCKS);
    bool gap = false;

    for (int j = SIDE_BLOCKS / 2; j < clear.h - SIDE_BLOCKS / 2; j++)
        for (int i = SIDE_BLOCKS / 2; i < clear.w - SIDE_BLOCKS / 2; i++)
            if (*at(clear, i, j) == 0)
                gap = true;

    discard(clear.p);

    return gap;
}

void fit_window(Frame *f, bool first) {
    bool detailed = f->panorama && fmax(f->scale.x, f->scale.y) < 5;

    f->reference = esri(f, 1);
    if (detailed && needs_finer_reference(f->reference)) {
        // Use a single reference for the whole window. Downsample actual
        // fine imagery without changing the pixel support or accuracy tests.
        f->detail = esri(f, .5);
        discard(f->reference.p);
        f->reference = reduce_image(f->detail, 2);
    }

    Image initial = render(f, 1, true);

    coarse(f, initial, f->reference, first);
    discard(initial.p);
    Grid *g = &f->camera.grid;

    for (int pass = 0; pass < 4; pass++) {
        void *mark = checkpoint();
        Image photo = render(f, 1, true);
        Costs c = pass == 0 || pass == 3 ? measure(f->reference, photo, false)
                                         : fine_match(f->reference, photo);
        bool terrain = pass == 1 && f->panorama;
        float *peak = NULL;
        Matches ties =
            shifts(photo, f->reference, &c, pass == 3 ? 12. : 4., false, terrain ? &peak : NULL);

        free_costs(&c);
        Point *delta = smooth_motion(&ties, g, 85.);

        if (terrain)
            relief(f, ties, peak, delta);

        update_grid(g, delta);
        rewind_work(mark);
    }

    if (detailed)
        refine_detail(f);
}

static Point bound(Point d, double limit) {
    return mul(d, 1. / sqrt(1. + len2(d) / (limit * limit)));
}

void refine(Frame *f, Point *streets) {
    if (!f->detail.p)
        return;

    void *mark = checkpoint();
    Grid *g = &f->camera.grid;
    size_t n = area(g->w, g->h);
    Image photo = render(f, .5, true), film, target;
    Matches fine = contours(f, photo, &film, &target);

    discard(photo.p);
    discard(film.p);
    discard(target.p);
    double *trust = temporary(n, sizeof(double));

    proximity(&fine, g, trust);
    Image exact = render(f, 1, false);
    Costs wide = correlate(f->reference, exact, 10, BROAD, false, 10);
    Matches a = shifts(exact, f->reference, &wide, 12., false, NULL);

    free_costs(&wide);
    discard(exact.p);
    Point *line = smooth_motion(&a, g, 85.);
    Frame probe = *f;

    probe.camera.grid.v = temporary(n, sizeof(Point));
    memcpy(probe.camera.grid.v, g->v, n * sizeof(Point));
    Point *shift = temporary(n, sizeof(Point));

    for (size_t i = 0; i < n; i++) {
        double w = trust[i] / 85.;

        trust[i] = exp(-.5 * w * w);
        streets[i] =
            add(mul(bound(streets[i], 100), trust[i]), mul(bound(mul(line[i], 10.), 8), 1 - trust[i]));
        shift[i] = mul(streets[i], .1);
    }

    update_grid(&probe.camera.grid, shift);
    film = render(&probe, 1, true);
    Costs c = measure(f->reference, film, false);
    bool *keep = training_mask(&c);
    float *quality = quality_weights(film, f->reference, &c, keep);
    float *weights = reliability(&c, keep, quality);
    Shift *moves = estimate(&c, keep, 4., weights, false, -1);
    Matches samples = {0};

    for (int y = 0; y < c.h; y++)
        for (int x = 0; x < c.w; x++) {
            Shift s = moves[y * c.w + x];
            if (!s.ok)
                continue;

            double separation = clamp(s.separation / s.peak, 0, 1);
            add_match(&samples, pt(x * 24 + 11.5, y * 24 + 11.5),
                      mul(s.d, separation / (1 + separation)));
        }

    Point *extra = smooth_motion(&samples, g, 85.);

    for (size_t i = 0; i < n; i++)
        streets[i] = add(streets[i], mul(extra[i], 10 * trust[i]));

    rewind_work(mark);
}

void refine_skew(Frame *f, Point *delta) {
    Grid *g = &f->camera.grid;
    void *mark = checkpoint();
    Image photo = render(f, 1, false), softness;
    Image target = optical_resolution(photo, f->reference, &softness);
    Costs c = measure(target, photo, false);
    Matches broad = shifts(photo, target, &c, 6., false, NULL);

    free_costs(&c);
    Point *across = smooth_motion(&broad, g, 85.);
    Image high = render(f, .5, false);
    Image reference = f->detail.p ? f->detail : esri(f, .5);
    Costs fine = correlate(reference, high, 5, CONTOUR, false, 20);
    Costs medium = correlate(reference, high, 5, MEDIUM, false, 20);

    for (size_t i = 0; i < area(fine.w, fine.h) * BINS; i++)
        fine.values[i] = .5f * (fine.values[i] + medium.values[i]);

    free_costs(&medium);
    Matches samples = shifts(photo, f->reference, &fine, 2.5, false, NULL);

    for (int i = 0; i < samples.n; i++)
        samples.a[i].d = mul(samples.a[i].d, 5);

    Point *motion = smooth_motion(&samples, g, 52.);

    for (int j = 0; j < g->h; j++) {
        float *row = at(photo, 0, imin(photo.h - 1, j * GAP));
        int left = 0, right = photo.w - 1;

        while (left < photo.w && row[left] <= 1)
            left++;

        while (right >= 0 && row[right] <= 1)
            right--;

        if (left > right) {
            left = 0;
            right = photo.w - 1;
        }

        for (int i = 0; i < g->w; i++) {
            int k = j * g->w + i;
            double d = fmax(0., fmin(i * GAP - left, right - i * GAP)) / (6 * PATCH);

            motion[k].x += exp(-.5 * d * d) * (10 * across[k].x - motion[k].x);
            delta[k] = bound(motion[k], 7.);
        }
    }

    rewind_work(mark);
}
