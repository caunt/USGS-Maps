#include "vision.h"
#include <string.h>

// Scanners can compress the ground into a narrow band well above zero.
// Compare exposure quartiles on the training lattice. The same continuous
// tone curve applies to the whole window, with fixed black and white points.
void match_contrast(Image film, Image reference, int block) {
    if (block < 1 || film.w != reference.w || film.h != reference.h)
        reject("incompatible contrast grids");

    int hist[2][256] = {0}, n = 0;
    int step = imax(1, block / 6);

    for (int y = step / 2; y < film.h; y += step)
        for (int x = step / 2; x < film.w; x += step) {
            if (reserved(x / block, y / block))
                continue;

            float a = *at(film, x, y), b = *at(reference, x, y);
            if (!(a >= 2 && a <= 255 && b >= 2 && b <= 255))
                continue;

            hist[0][(int)a]++;
            hist[1][(int)b]++;
            n++;
        }

    if (!n)
        return;

    int lo[2], hi[2];

    for (int k = 0; k < 2; k++) {
        int sum = 0, j = 0;

        while (4 * sum < n)
            sum += hist[k][j++];

        lo[k] = j - 1;

        while (4 * sum < 3 * n)
            sum += hist[k][j++];

        hi[k] = j - 1;
    }

    int width = hi[0] - lo[0], target = hi[1] - lo[1];

    if (width <= 0 || width >= target || hi[0] >= 255 || hi[1] >= 255)
        return;

    float blend = 1.f - (float)width / (float)target;
    float lower = (float)(lo[1] - 1) / (float)(lo[0] - 1);
    float mid = (float)target / (float)width;
    float upper = (float)(255 - hi[1]) / (float)(255 - hi[0]);

    for (size_t i = 0; i < count_pixels(film); i++) {
        float v = film.p[i];

        if (v <= 1 || v >= 255)
            continue;

        float level;

        if (v < (float)lo[0])
            level = 1.f + (v - 1.f) * lower;
        else if (v > (float)hi[0])
            level = 255.f - (255.f - v) * upper;
        else
            level = (float)lo[1] + (v - (float)lo[0]) * mid;

        film.p[i] += blend * (level - v);
    }
}

static Costs fine_match(Image target, Image photo, int pitch) {
    Costs a = correlate(target, photo, pitch, BASIC, false, 10);

    blend_scores(a, target, photo, FINE, .35f, .65f, NULL);

    return a;
}

static Tree *proximity(const Matches *m, const Grid *g, double *distances) {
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

    return index;
}

static Matches contours(const Frame *f, Image photo, Image *film, Image *target) {
    match_contrast(photo, f->detail, 2 * PATCH);
    *film = reduce_image(photo, 2);
    *target = reduce_image(f->detail, 2);
    Costs scores = correlate(f->detail, photo, 5, CONTOUR, false, 10);
    Matches ties = shifts(*film, *target, &scores, 2., true, NULL);

    free_costs(&scores);

    return ties;
}

// Both sets are ordered by patch row, then column, in the 10 m grid.
// Count a missing fine measurement as a disagreement. Require the two
// scales to agree within 5 m on half the anchors and 10 m on four fifths.
bool consistent_contours(Matches fine, Matches anchors) {
    int j = 0, close = 0, supported = 0;

    for (int i = 0; i < anchors.n && j < fine.n; i++) {
        Point p = anchors.a[i].p;

        while (j < fine.n && (fine.a[j].p.y < p.y || (fine.a[j].p.y == p.y && fine.a[j].p.x < p.x)))
            j++;

        if (j == fine.n || fine.a[j].p.x != p.x || fine.a[j].p.y != p.y)
            continue;

        double error = 10 * length(sub(fine.a[j].d, anchors.a[i].d));

        close += error <= 5;
        supported += error <= 10;
    }

    return anchors.n > 0 && 2 * close >= anchors.n && 5 * supported >= 4 * anchors.n;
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

    if (f->trust) {
        if (!consistent_contours(fine, anchors)) {
            rewind_work(mark);

            return;
        }

        f->refine_drift = true;
    }

    double *d = temporary(area(g->w, g->h), sizeof(double));

    proximity(&fine, g, d);
    Point *delta = smooth_motion(&anchors, g, 85.), *edges = smooth_motion(&fine, g, 42.);

    for (int i = 0; i < g->w * g->h; i++) {
        double weight = 1 / (1 + pow(d[i] / 85., 4));

        // Nothing confirms the broad match far from fine contours. A fitted
        // terrain camera is the better estimate there.
        Point far = terrain_fitted(f) ? pt(0, 0) : delta[i];

        delta[i] = add(far, mul(sub(edges[i], far), weight));
    }

    log_line("%s matched %d fine and %d broad contours", f->film->id, fine.n, anchors.n);
    update_grid(g, delta);
    // Keep the broad support estimate when measuring fine contours
    // after a wide sweep. It also covers gaps between fine matches.
    if (!f->trust)
        f->trust = d;

    rewind_keeping(mark, f->trust);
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

// Check the unaltered negative before fitting. A training patch with
// most samples in the lowest two bits identifies real shadow texture.
// Empty scanner borders do not count.
bool underexposed(Image film) {
    for (int j = 0; j < film.h / PATCH; j++)
        for (int i = 0; i < film.w / PATCH; i++) {
            if (reserved(i, j))
                continue;

            int dim = 0;

            for (int y = 0; y < PATCH; y++) {
                const float *p = at(film, i * PATCH, j * PATCH + y);

                for (int x = 0; x < PATCH; x++)
                    dim += p[x] > 0 && p[x] < 4;
            }

            if (dim > PATCH * PATCH / 2)
                return true;
        }

    return false;
}

// A 20 m training block spans a complete 2x2 group of 10 m blocks.
// Keep the full sampling pitch when either film axis resolves finer detail.
int training_step(const Frame *f) {
    return !f->panorama && imin(f->w, f->h) >= 1800 && fmin(f->scale.x, f->scale.y) >= 20 ? 2 : 1;
}

// Pixels below 5 m resolve the contours on the 5 m grid. A frame also needs
// a camera fitted to the terrain, for the places without any contour.
static bool resolves_contours(const Frame *f) {
    return (f->panorama || terrain_fitted(f)) && fmax(f->scale.x, f->scale.y) < 5;
}

static bool measure_camera(Frame *f, bool first, bool detailed) {
    if (training_step(f) == 2) {
        // The initial camera fit reads its own wider view at 60 m.
        coarse(f, (Image){0}, (Image){0}, first);
        f->reference = esri(f, 2.);

        return false;
    }

    f->reference = detailed && f->guided ? (Image){0} : esri(f, 1);
    if (detailed && (f->guided || needs_finer_reference(f->reference))) {
        // Use a single reference for the whole window. Downsample actual
        // fine imagery without changing the pixel support or accuracy tests.
        f->detail = esri(f, .5);
        discard(f->reference.p);
        f->reference = reduce_image(f->detail, 2);
    }

    f->shadows = false;
    Image initial = render(f, 1, true);

    f->shadows = detailed && underexposed(initial);
    if (f->rugged && f->shadows)
        recover_shadows(initial, 1.);
    else if (detailed)
        match_contrast(initial, f->reference, PATCH);

    coarse(f, initial, f->reference, first);
    // Keep the dense grid where missing coverage already limits landmarks.
    bool reduce = fmin(f->scale.x, f->scale.y) >= 20 && !needs_finer_reference(initial) &&
                  !needs_finer_reference(f->reference);

    discard(initial.p);

    return reduce;
}

void start_window(Frame *f, bool first) {
    f->reduced = measure_camera(f, first, resolves_contours(f));
}

static void follow_terrain(Frame *f) {
    void *mark = checkpoint();
    Texture reference = filter_texture(f->reference, true, f->guided);

    for (int step = 4; step >= 2; step /= 2) {
        void *band = checkpoint();
        Image photo = render(f, 1, true);
        Image target = texture_band(reference, step);
        Image film = texture_band(filter_texture(photo, true, f->guided), step);
        Matches ties = patches(target, film, PATCH / 2, .85 * 2 / 3, 16);
        Matrix scale = resize_map(f->w, f->h, target.w, target.h);
        int n = 0;

        for (int i = 0; i < ties.n; i++) {
            Match m = ties.a[i];
            Point p = project(scale, m.p);

            if (reserved((int)((p.x + .5) / PATCH), (int)((p.y + .5) / PATCH)))
                continue;

            ties.a[n++] = (Match){p, mul(sub(project(scale, m.d), p), 1. / step)};
        }

        ties.n = n;
        terrain_motion(&f->camera.grid, ties, step);
        rewind_work(band);
    }

    rewind_work(mark);
}

void fit_window(Frame *f, bool first) {
    bool detailed = resolves_contours(f);

    bool reduce = f->reference.p ? f->reduced : measure_camera(f, first, detailed);

    if (f->panorama && f->w == f->extent.right - f->extent.left &&
        f->h == f->extent.bottom - f->extent.top) {
        Point origin = aperture_origin(f);

        // An approximate catalogue footprint can put part of the negative
        // outside the reference raster. Reproject the entire exposure and
        // keep both sets of camera controls separate from verification.
        if (origin.x != f->origin.x || origin.y != f->origin.y) {
            Matches earlier = f->controls;

            discard(f->reference.p);
            discard(f->detail.p);
            f->detail = (Image){0};
            f->origin = origin;
            f->core = f->extent = (Bounds){origin.x, origin.y, origin.x + f->w, origin.y + f->h};
            f->camera.base = f->camera.grid;
            f->camera.grid = new_grid(f->w / GAP + 2, f->h / GAP + 2, origin, GAP);
            reduce = measure_camera(f, true, detailed);

            for (int i = 0; i < f->controls.n; i++)
                add_match(&earlier, f->controls.a[i].p, f->controls.a[i].d);

            discard(f->controls.a);
            f->controls = earlier;
        }
    }

    Grid *g = &f->camera.grid;

    if (f->rugged && f->shadows)
        follow_terrain(f);

    int pitch = training_step(f);
    Image reduced = reduce ? reduce_image(f->reference, 2) : (Image){0};

    // A narrow field needs a centered terrain fit and a second local
    // measurement before estimating broad motion.
    bool wide_sweep = f->panorama && !f->narrow;
    int passes = wide_sweep || pitch == 2 ? 2 : 4;

    for (int i = 0; i < passes; i++) {
        int pass = passes == 2 ? 2 * i + 1 : i;
        void *mark = checkpoint();
        bool terrain = pass == 1 && f->panorama;
        bool early = reduced.p && !terrain && pass < 3;
        int step = early ? 2 : pitch;
        Image ref = early ? reduced : f->reference;
        Image photo = render(f, step, step == 1);

        if (detailed)
            match_contrast(photo, ref, PATCH / step);

        if (pitch > 1 && pass == 3) {
            Image softness;

            ref = optical_resolution(photo, ref, step, &softness);
            discard(softness.p);
        }

        Costs c = pass == 0 || pass == 3 ? measure(ref, photo, 10 * step, false, NULL)
                                         : fine_match(ref, photo, 10 * step);
        float *peak = NULL;
        // Keep the final neighbourhood at 2.88 km on either sampling grid.
        double sigma = pass == 3 ? 12. / c.spacing : 4.;
        Matches ties = shifts(photo, ref, &c, sigma, pitch > 1 && pass < 3, terrain ? &peak : NULL);

        free_costs(&c);
        // Keep the same neighbourhood in patch units as the grid spacing changes.
        Point *delta = smooth_motion(&ties, g, 85. * step);

        if (terrain)
            relief(f, ties, peak, delta);

        update_grid(g, delta);
        if (detailed && tilted_sweep(f) && pass == 3) {
            double *trust = temporary(area(g->w, g->h), sizeof(double));

            proximity(&ties, g, trust);
            rewind_keeping(mark, trust);
            f->trust = trust;
        } else
            rewind_work(mark);
    }

    discard(reduced.p);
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
    double *trust = f->trust;

    // Recompute the support after the fine correction moves the camera.
    if (f->narrow) {
        void *fine_mark = checkpoint();
        Image photo = render(f, .5, true), smoothed, target;
        Matches fine = contours(f, photo, &smoothed, &target);

        proximity(&fine, g, trust);
        rewind_work(fine_mark);
    }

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
        Point road = bound(streets[i], 100);
        Point far = terrain_fitted(f) ? road : bound(mul(line[i], 10.), 8);

        streets[i] = add(mul(road, trust[i]), mul(far, 1 - trust[i]));
        shift[i] = mul(streets[i], .1);
    }

    update_grid(&probe.camera.grid, shift);
    Image film = render(&probe, 1, true);
    Costs c = measure(f->reference, film, 10, false, NULL);
    bool *keep = training_mask(&c);
    float *quality = quality_weights(film, f->reference, &c, keep);
    float *weights = reliability(&c, keep, quality);
    Shift *moves = estimate(&c, keep, 4., weights, false, -1, NULL);

    confirm_peaks(&c, keep, moves, false);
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

    if (samples.n < 30)
        reject("too few independent road refinement landmarks (%d)", samples.n);

    Point *extra = smooth_motion(&samples, g, 85.);

    for (size_t i = 0; i < n; i++)
        streets[i] = add(streets[i], mul(extra[i], 10 * trust[i]));

    rewind_work(mark);
}

static Point *broad_motion(const Frame *f, Image photo, double radius) {
    void *mark = checkpoint();
    Image soft;
    Image target = f->narrow ? optical_resolution(photo, f->reference, 1, &soft) : f->reference;
    Costs c = f->narrow ? measure(target, photo, 10, false, NULL)
                        : correlate(target, photo, 10, WIDE, false, 10);
    Matches broad = shifts(photo, target, &c, radius, false, NULL);

    free_costs(&c);
    Point *motion = smooth_motion(&broad, &f->camera.grid, 85.);

    rewind_keeping(mark, motion);

    return motion;
}

static Matches fine_offsets(const Frame *f, Image photo) {
    void *mark = checkpoint();
    Image high = render(f, .5, !f->narrow);
    Image reference = f->detail.p ? f->detail : esri(f, .5);

    match_contrast(high, reference, 2 * PATCH);
    Costs fine = correlate(reference, high, 5, CONTOUR, false, 20);

    if (f->narrow)
        blend_scores(fine, reference, high, MEDIUM, .5f, .5f, NULL);

    Matches samples = shifts(photo, f->reference, &fine, f->narrow ? 2.5 : 3.4, false, NULL);

    rewind_keeping(mark, samples.a);

    return samples;
}

void refine_roads(Frame *f, Point *delta) {
    void *mark = checkpoint();
    const Grid *g = &f->camera.grid;
    Image photo = render(f, 1, false);
    Point *broad = broad_motion(f, photo, 12.);
    Matches samples = fine_offsets(f, photo);
    Point *fine = smooth_motion(&samples, g, 52.);

    // Compare the two image estimates in metres. Use a half step from
    // their mean for small residuals, and the road fit where it resolves
    // a larger shift. Disagreement between image scales limits both.
    for (size_t i = 0; i < area(g->w, g->h); i++) {
        Point a = mul(broad[i], 10.), b = mul(fine[i], 5.);
        double weight = clamp(2. - length(sub(a, b)) / ROAD_SIGMA, 0., 1.);
        double road = clamp(length(delta[i]) / ROAD_SIGMA - .5, 0., 1.);
        Point image_step = mul(add(a, b), .25 * (1. - road));

        delta[i] = mul(add(mul(delta[i], road), image_step), weight);
    }

    rewind_work(mark);
}

typedef struct {
    int first, last;
} Span;

static Span photo_span(const float *line, int length_px, int stride) {
    int first = 0, last = length_px - 1;

    while (first < length_px && line[first * stride] <= 1)
        first++;

    while (last >= 0 && line[last * stride] <= 1)
        last--;

    return first <= last ? (Span){first, last} : (Span){0, length_px - 1};
}

static double boundary_weight(Span span, int position, double radius) {
    double d = fmax(0., fmin(position - span.first, span.last - position)) / radius;

    return exp(-.5 * d * d);
}

// At an exposure edge the centroid of nearby controls is displaced
// towards the interior. Estimate the trend along that direction and
// extrapolate by at most one observed standard deviation.
Point edge_trend(const Matches *samples, const Tree *tree, Point p, Point motion, double radius) {
    Neighbour near[NEAREST_CONTROLS];
    int n = nearest(tree, p, NEAREST_CONTROLS, near);
    double weight[NEAREST_CONTROLS], sum = 0, squares = 0;
    Point center = {0}, mean = {0};

    for (int i = 0; i < n; i++) {
        Match m = samples->a[near[i].i];
        double r = near[i].distance / radius;
        double w = exp(-.5 * r * r) / (1. + len2(sub(m.d, motion)) / 25.);

        weight[i] = w;
        center = add(center, mul(sub(m.p, p), w));
        mean = add(mean, mul(m.d, w));
        sum += w;
        squares += w * w;
    }

    if (sum < .05 || len2(center) < 1e-12 || sum * sum < 8 * squares)
        return pt(0, 0);

    double effective = sum * sum / squares;
    double distance = length(center) / sum;
    Point axis = mul(center, 1. / length(center));

    mean = mul(mean, 1. / sum);
    double spread = 0, power = 0;
    Point cross = {0};

    for (int i = 0; i < n; i++) {
        Match m = samples->a[near[i].i];
        // A biased centroid can also arise from uneven sampling inside
        // the image. Extrapolate only beyond the observed positions.
        double projection = dot2(sub(m.p, p), axis);

        if (projection <= 0)
            return pt(0, 0);

        double d = projection - distance;
        Point error = sub(m.d, mean);

        spread += weight[i] * d * d;
        power += weight[i] * len2(error);
        cross = add(cross, mul(error, weight[i] * d));
    }

    if (spread < 1e-9 || power < 1e-9 || distance * distance * effective * sum <= spread)
        return pt(0, 0);

    // Adjust the explained variance for the fitted intercept and slope.
    double score = len2(cross) / (spread * power);
    double gain = clamp(1. - (1. - score) * (effective - 1.) / (effective - 2.), 0., 1.);

    return mul(cross, -gain * fmin(distance, sqrt(spread / sum)) / spread);
}

void refine_skew(Frame *frame, Point *delta) {
    Frame window = *frame;
    Frame *f = &window;
    Grid *g = &f->camera.grid;
    void *mark = checkpoint();

    // Large frames release their map windows between fitting stages.
    // Load only for the duration of this correction.
    if (!f->reference.p)
        f->reference = esri(f, 1.);

    Image photo = render(f, 1, false);
    Point *across = broad_motion(f, photo, 6.);
    // Interpolated training coordinates have quantization variance pitch^2 / 12.
    double variance = len2(f->scale) / 12.;
    Matches samples = fine_offsets(f, photo);

    for (int i = 0; i < samples.n; i++)
        samples.a[i].d = mul(samples.a[i].d, 5);

    const double radius = 52.;
    Point *motion = smooth_motion(&samples, g, radius);
    double *distance = temporary(area(g->w, g->h), sizeof(double));
    Span *columns = temporary((size_t)g->w, sizeof(Span));

    Tree *tree = proximity(&samples, g, distance);

    for (int x = 0; x < g->w; x++)
        columns[x] = photo_span(at(photo, imin(photo.w - 1, x * GAP), 0), photo.h, photo.w);

    for (int y = 0; y < g->h; y++) {
        Span row = photo_span(at(photo, 0, imin(photo.h - 1, y * GAP)), photo.w, 1);

        for (int x = 0; x < g->w; x++) {
            int k = y * g->w + x;
            Point wide = mul(across[k], 10.);
            double end_weight = boundary_weight(row, x * GAP, 6 * PATCH);
            double edge = boundary_weight(columns[x], y * GAP, 7 * PATCH);
            double boundary = fmax(edge, end_weight);
            Point trend = {0};

            if (!f->narrow && distance[k] < radius && boundary >= exp(-4.5))
                trend = edge_trend(&samples, tree, pt(x * GAP, y * GAP), motion[k], radius);

            motion[k].x += end_weight * (wide.x - motion[k].x);

            // Close to the film edge the nearest fine match may be well
            // outside its smoothing radius. Use the wider measurement there.
            double missing = 1. - 1. / (1. + pow(distance[k] / radius, 4));
            Point d = add(motion[k], mul(sub(wide, motion[k]), missing * edge));

            d = add(d, mul(trend, boundary * (1. - missing)));

            double influence = f->narrow ? 1. : len2(d) / (len2(d) + variance);

            // Without consistent contours, damp tilt estimates smaller than
            // one pixel of the fine reference.
            if (f->rugged && !f->refine_drift)
                influence *= len2(d) / (len2(d) + 25.);

            delta[k] = bound(mul(d, influence), 7.);
        }
    }

    rewind_work(mark);
}

// Measure remaining drift on training blocks after the road and tilt fits.
// Avoid applying the full motion twice where fine contours already
// corrected the camera. If roads and lines correct the result afterwards,
// a small drift counts as well.
static void exposure_motion(Frame *f, Point *delta, bool final, bool guided) {
    bool split = !f->refine_drift && !f->rugged;

    if (!f->detail.p || (split && !f->reference.p))
        return;

    void *mark = checkpoint();
    const Grid *g = &f->camera.grid;
    Image photo = render(f, 1, false), softness;
    Image reference = optical_resolution(photo, f->reference, 1, &softness);
    DetailScores detail;
    Costs base = measure(reference, photo, 10, false, &detail);
    Costs joint = joint_scores(base, detail);

    discard(base.values);
    discard(detail.symmetric);
    Matches samples =
        split ? consistent_drift(&joint) : shifts(photo, reference, &joint, 12., false, NULL);

    if (samples.n < 30)
        reject("too few independent drift landmarks (%d)", samples.n);

    Point *motion = smooth_motion(&samples, g, 85.);
    double *distance = NULL;

    if (split) {
        // Without global contour agreement, confine each correction
        // to nearby measurements supported by both training halves.
        distance = temporary(area(g->w, g->h), sizeof(double));
        proximity(&samples, g, distance);
    }

    Point *wide = NULL;

    if (final) {
        // Where the local fit is below the source sampling uncertainty,
        // anchor it with a displacement measured over a larger footprint.
        Matches support = shifts(photo, reference, &joint, 18., false, NULL);

        wide = smooth_motion(&support, g, 1.5 * 85.);
    }

    double variance = len2(f->scale) / 12.;

    for (int i = 0; i < g->w * g->h; i++) {
        Point d = mul(motion[i], 10.);
        double gain = len2(d) / (len2(d) + variance);

        if (distance) {
            // The mean of two independent 10 m matches contributes half
            // the two-axis quantization variance of a single match. Both
            // halves pool many blocks and need this only without a guide.
            double noise = variance + (guided ? 0. : 10. * 10. / 12.);

            gain = fmax(0., 1. - noise / fmax(1e-12, len2(d)));
            gain /= 1. + pow(distance[i] / 85., 4);
        }

        delta[i] = mul(bound(d, 7.), (f->refine_drift ? .5 : 1.) * gain);
        if (wide) {
            // Near the physical aperture a broad correlation window
            // loses its outer support. Estimate the remaining motion
            // there without treating internal tile joins as film edges.
            Point p = add(g->origin, pt((i % g->w) * g->gap, (i / g->w) * g->gap));
            Point film = scan_point(&f->camera, p);
            const double *box = f->camera.bounds;
            double dx = fmin(film.x - box[0], box[2] - film.x) * f->scale.x;
            double dy = fmin(film.y - box[1], box[3] - film.y) * f->scale.y;
            double radius = fmax(0., fmin(dx, dy)) / (12. * PATCH * 10.);
            Point correction = add(delta[i], mul(bound(mul(wide[i], 10.), 7.), 1. - gain));

            delta[i] = mul(correction, exp(-.5 * radius * radius));
        }
    }

    rewind_work(mark);
}

void refine_exposure(Frame *f, Point *delta) {
    exposure_motion(f, delta, false, false);
}

void guided_exposure(Frame *f, Point *delta) {
    exposure_motion(f, delta, false, true);
}

void final_exposure(Frame *f, Point *delta) {
    exposure_motion(f, delta, true, false);
}
