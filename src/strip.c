#include "vision.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

Texture filter_texture(Image source, bool training, bool multiscale) {
    int w = source.w, h = source.h;
    Image x = image(w, h), mask = image(w, h);

    for (int y = 0; y < h; y++)
        for (int i = 0; i < w; i++) {
            float valid = (!training || !reserved(i / 24, y / 24)) ? 1.f : 0.f;
            *at(x, i, y) = *at(source, i, y) * valid;
            *at(mask, i, y) = valid;
        }

    Image mass = image(w, h);

    gaussian(x, x, 1.15, 0, false);
    gaussian(mask, mass, 1.15, 0, false);

    // Film grain can be stronger than the landscape at a single scale.
    // For weak poses favour detail that also survives the next octave.
    Image slow = {0}, support = {0};

    if (multiscale) {
        slow = image(w, h);
        support = image(w, h);
        gaussian(x, slow, 2.3, 0, false);
        gaussian(mass, support, 2.3, 0, false);
    }

    for (size_t i = 0; i < count_pixels(x); i++) {
        float valid = mask.p[i];
        float scale = mass.p[i] > .01f ? mass.p[i] : .01f;
        float detail = fabsf(source.p[i] * valid - x.p[i] * valid / scale);

        if (multiscale) {
            float broader = x.p[i] / scale - slow.p[i] / fmaxf(.01f, support.p[i]);

            detail = sqrtf(detail * fabsf(broader));
        }

        x.p[i] = detail < 30.f ? detail : 30.f;
    }

    discard(slow.p);
    discard(support.p);
    discard(mass.p);

    return (Texture){x, mask};
}

Image texture_band(Texture source, int step) {
    Image x = source.detail, mask = source.mask;
    int w = x.w, h = x.h;
    int a = (int)lrint((double)w / step), b = (int)lrint((double)h / step);
    // The reduction grid starts at the first film pixel, including partial edge bins.
    Image high = image(a, b), weight = image(a, b);

    for (int y = 0; y < b; y++)
        for (int i = 0; i < a; i++) {
            float sum = 0, amount = 0;
            int right = imin(w, (i + 1) * step), bottom = imin(h, (y + 1) * step);

            for (int j = y * step; j < bottom; j++)
                for (int k = i * step; k < right; k++) {
                    sum += *at(x, k, j);
                    amount += *at(mask, k, j);
                }

            float n = (float)((right - i * step) * (bottom - y * step));
            *at(high, i, y) = sum / n;
            *at(weight, i, y) = amount / n;
        }

    gaussian(high, high, .8, 0, false);
    gaussian(weight, weight, .8, 0, false);
    Image mean = image(a, b), den = image(a, b), variance = image(a, b);

    for (size_t i = 0; i < count_pixels(high); i++) {
        high.p[i] = logf(.45f + high.p[i] / fmaxf(1e-6f, weight.p[i]));
        mean.p[i] = high.p[i] * weight.p[i];
    }

    gaussian(mean, mean, 9, 0, false);
    gaussian(weight, den, 9, 0, false);

    for (size_t i = 0; i < count_pixels(high); i++) {
        high.p[i] -= mean.p[i] / fmaxf(.00001f, den.p[i]);
        variance.p[i] = high.p[i] * high.p[i] * weight.p[i];
    }

    gaussian(variance, variance, 12, 0, false);
    gaussian(weight, den, 12, 0, false);

    for (size_t i = 0; i < count_pixels(high); i++) {
        float var = variance.p[i] / fmaxf(.00001f, den.p[i]);

        high.p[i] = weight.p[i] > .01f ? (float)clamp(high.p[i] / sqrtf(.018f + var), -2., 2.) : 0;
    }

    discard(mean.p);
    discard(den.p);
    discard(variance.p);
    discard(weight.p);

    return high;
}

static Image panorama(const Camera *c, Bounds box, int factor) {
    int w = (int)lrint((box.right - box.left) / factor), h = (int)lrint((box.bottom - box.top) / factor);
    Image out = image(w, h);
    Matrix global = resize_map((int)lrint(box.right - box.left), (int)lrint(box.bottom - box.top), w, h);

    global.v[2] += box.left;
    global.v[5] += box.top;

    int order[MAX_SHEETS];

    sheet_order(c, order, false);

    for (int i = 0; i < c->n; i++) {
        const Sheet *s = c->sheet + order[i];
        Rect b = s->clip;
        int dx = b.right - b.left, dy = b.bottom - b.top;
        int nx = (int)lrint((double)dx / factor), ny = (int)lrint((double)dy / factor);
        Image raw = read_sheet(s, b, nx, ny);
        Matrix local = resize_map(dx, dy, nx, ny);

        local.v[2] += b.left;
        local.v[5] += b.top;
        Matrix mapping = compose(inverse(local), compose(s->transform, global));

        for (size_t k = 0; k < count_pixels(raw); k++)
            raw.p[k] = nearbyintf(raw.p[k]);

        int workers = parallelism();
#pragma omp parallel for num_threads(workers) schedule(static) if (workers > 1)

        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                Point p = project(mapping, pt(x, y));
                if (p.x >= 0 && p.y >= 0 && p.x < nx && p.y < ny)
                    *at(out, x, y) = nearbyintf(linear(raw, p.x, p.y));
            }

        discard(raw.p);
    }

    return out;
}

enum { SECTIONS = 15, OPTIONS = 8, DOWNSAMPLE = 16 };

typedef struct {
    Point p;
    double score, sy;
    int sign;
} Vote;

static int strongest(const void *a, const void *b) {
    const Vote *p = a, *q = b;

    return (p->score < q->score) - (p->score > q->score);
}

typedef struct {
    double center, radius, vertical, dx, dy;
} View;

// Where the catalogue puts a point of the sweep on the working plane, and
// the size of its surroundings relative to a sweep around the nadir. Film
// that lies the other way round shows the opposite side of the sweep.
typedef struct {
    double x;
    Point size;
} Spot;

static Spot catalogue_spot(const Camera *c, double angle, bool turned) {
    Point view = pt(c->span.x * (.5 + .5 * tan(angle) / tan(c->theta)), c->span.y * .5);

    if (turned)
        view.x = c->span.x - view.x;

    // Without a direction the working plane is the view itself.
    if (!(c->curve > 0))
        return (Spot){view.x * 4, pt(1, 1)}

        ;

    Point p = out_of_view(c, view), right = out_of_view(c, add(view, pt(1, 0))),
          down = out_of_view(c, add(view, pt(0, 1)));

    return (Spot){p.x * 4, pt(right.x - p.x, down.y - p.y)};
}

static int search_section(Matcher *global, Image ref, Image src, int x, int half, Vote *selected,
                          const View views[2]) {
    Vote peaks[180];
    int found = 0;

    for (int sign = 1; sign >= -1; sign -= 2) {
        Matcher *m = global;
        int left = 0, right = ref.w;
        View view = views[sign < 0];
        double center = view.center;

        if (!global) {
            double extent = view.radius + half * view.dx;

            left = imax(0, (int)floor(center - extent));
            right = imin(ref.w, (int)ceil(center + extent));
            if (right <= left)
                continue;

            m = new_matcher(right - left, ref.h, 1);
            matcher_set(m, at(ref, left, 0), ref.w, count_pixels(ref));
        }

        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 3; j++)
                for (int k = -1; k <= 1; k++) {
                    double sx = global ? .8 + .15 * i : view.dx * (.88 + .06 * i);
                    double sy = global ? .8 + .15 * j : view.dy * (.92 + .08 * j);
                    double shear = k * (global ? .15 : .06);
                    int w = (int)lrint(1.65 * half * sx), h = (int)lrint(1.6 * half * sy);
                    if (w > right - left || h > ref.h || !w || !h)
                        continue;

                    Image pattern = image(w, h);

                    for (int v = 0; v < h; v++)
                        for (int u = 0; u < w; u++) {
                            double along =
                                (u - w * .5 + (global ? 0 : shear * (v - h * .5))) * sign / sx;
                            double across = (v - h * .5 - shear * (u - w * .5)) * sign / sy;
                            double px = nearbyint((x + along) * 32.) / 32.,
                                   py = nearbyint((src.h * .5 + across) * 32.) / 32.;
                            if (px >= x - half && px < x + half)
                                *at(pattern, u, v) = sample(src, px, py);
                        }

                    Image scores = image(right - left - w + 1, ref.h - h + 1);
                    matcher_scores(m, pattern.p, w, h, w, count_pixels(pattern), scores.p, true);

                    // In a weak sweep several locations can have nearly
                    // equal peaks. Use the footprint uncertainty on both
                    // axes without narrowing the displacement search.
                    if (!global)
                        for (int v = 0; v < scores.h; v++) {
                            double dy = (v + .5 * (h - ref.h)) / fmax(1., view.vertical);

                            for (int u = 0; u < scores.w; u++) {
                                double dx = (u + left + .5 * w - center) / fmax(1., view.radius);
                                *at(scores, u, v) /= (float)(1. + dx * dx + dy * dy);
                            }
                        }

                    for (int rank = 0; rank < 2; rank++) {
                        int index = 0;

                        for (int t = 1; t < scores.w * scores.h; t++)
                            if (scores.p[t] > scores.p[index])
                                index = t;

                        if (scores.p[index] <= 0)
                            break;

                        int u = index % scores.w, v = index / scores.w;
                        peaks[found++] =
                            (Vote){pt(left + u + w * .5, v + h * .5), scores.p[index], sy, sign};

                        for (int row = imax(0, v - 10); row <= imin(v + 10, scores.h - 1); row++)
                            for (int col = imax(0, u - 10); col <= imin(u + 10, scores.w - 1); col++)
                                if ((row - v) * (row - v) + (col - u) * (col - u) <= 100)
                                    *at(scores, col, row) = -1;
                    }

                    discard(pattern.p);
                    discard(scores.p);
                }

        if (!global)
            close_matcher(m);
    }

    qsort(peaks, (size_t)found, sizeof(Vote), strongest);
    int n = 0;

    for (int i = 0; i < found && n < OPTIONS; i++) {
        bool ok = true;

        for (int j = 0; j < n; j++)
            if (length(sub(peaks[i].p, selected[j].p)) < 5)
                ok = false;

        if (ok)
            selected[n++] = peaks[i];
    }

    return n;
}

enum { LEVELS = 3 };

// One band for each of the first steps of the camera fit, from the coarsest.
static void overview_bands(Image source, bool training, int levels, Image *bands) {
    Texture texture = filter_texture(source, training, false);

    for (int i = 0; i < levels; i++) {
        void *mark = checkpoint();

        bands[i] = texture_band(texture, DOWNSAMPLE >> i);
        rewind_keeping(mark, bands[i].p);
    }

    discard(texture.detail.p);
    discard(texture.mask.p);
}

static void strip_map(const Frame *frame, Point pad, int levels, Image *bands) {
    int w = (int)ceil(frame->camera.span.x * 4 / 144) * 144 + 2 * (int)pad.x;
    int h = (int)ceil(frame->camera.span.y * 4 / 144) * 144 + 2 * (int)pad.y;

    for (int i = 0; i < levels; i++)
        bands[i] = image(w / (DOWNSAMPLE >> i), h / (DOWNSAMPLE >> i));

    for (int x = 0; x < w; x += 6912) {
        Frame part = *frame;

        part.origin = sub(pt(x, 0), pad);
        part.w = imin(6912, w - x);
        part.h = h;
        Image map = esri(&part, 1), reduced[LEVELS];

        overview_bands(map, true, levels, reduced);
        discard(map.p);

        for (int i = 0; i < levels; i++) {
            for (int y = 0; y < reduced[i].h; y++)
                memcpy(at(bands[i], x / (DOWNSAMPLE >> i), y), at(reduced[i], 0, y),
                       (size_t)reduced[i].w * sizeof(float));

            discard(reduced[i].p);
        }
    }
}

// Lay a reduced film over the map as the camera sees it.
static Image overlay(const Camera *c, Bounds box, int factor, Image film, Image map, int step,
                     Point pad) {
    Image out = image(map.w, map.h);
    Point *row = temporary((size_t)map.w, sizeof(Point));

    for (int y = 0; y < map.h; y++) {
        camera_row(c, sub(pt(.5 * step - .5, (y + .5) * step - .5), pad), step, map.w, row);

        for (int x = 0; x < map.w; x++)
            *at(out, x, y) = sample(film, (row[x].x - box.left + .5) / (factor * step) - .5,
                                    (row[x].y - box.top + .5) / (factor * step) - .5);
    }

    discard(row);

    return out;
}

// The first sweep covers the entire map. When the peaks do not span
// the film, project each section through the camera's scan angle and
// sample the local scale more finely around that prediction.
typedef struct {
    Camera *camera;
    Bounds box;
    double width;
    int factor, half;
    Image film, target;
    Point pad;
    bool guided;
    int *xs, *sizes;

    Vote (*votes)[2 * OPTIONS];
} SectionFit;

static void fit_section(int i, void *data) {
    SectionFit *job = data;
    Camera *c = job->camera;
    Image film = job->film, target = job->target;
    Bounds box = job->box;
    double width = job->width, height = box.bottom - box.top, xspan = c->span.x * 4,
           yspan = c->span.y * 4;
    int factor = job->factor, half = job->half, *xs = job->xs, *sizes = job->sizes;
    Point pad = job->pad;

    Vote(*votes)[2 * OPTIONS] = job->votes;
    if (atomic_load(&app.stop))
        reject("stopped");

    void *mark = checkpoint();
    Matcher *matcher = NULL;

    if (!job->guided) {
        matcher = new_matcher(target.w, target.h, 1);
        matcher_set(matcher, target.p, target.w, count_pixels(target));
    }

    xs[i] = half + (film.w - 2 * half) * i / (SECTIONS - 1);
    double theta = c->theta;
    double angle =
        ((xs[i] + .5) * DOWNSAMPLE * factor - (box.right - box.left) * .5) / width * 2 * theta;
    double cosine = cos(angle);
    View views[2];

    // Differentiate the cylindrical projection at this film column.
    // A partial strip can start anywhere in the missing film width.
    for (int turned = 0; turned < 2; turned++) {
        Spot spot = catalogue_spot(c, angle, turned);

        views[turned] =
            (View){.center = target.w * .5 + (spot.x - .5 * xspan) / DOWNSAMPLE,
                   .vertical = pad.y / DOWNSAMPLE,
                   .dx = xspan * factor / width * theta / tan(theta) / (cosine * cosine) * spot.size.x,
                   .dy = yspan * factor / height * cos(.7 * theta) / cosine * spot.size.y,
                   .radius = (2 * pad.x +
                              (1. - (box.right - box.left) / width) * theta / sin(2 * theta) * xspan) /
                             DOWNSAMPLE};
    }

    sizes[i] += search_section(matcher, target, film, xs[i], half, votes[i] + sizes[i], views);

    if (matcher)
        close_matcher(matcher);

    rewind_work(mark);
}

static int fit_strip(Frame *f, Bounds box, double width, int factor, Image film, Image target, Point pad,
                     bool guided, int sizes[SECTIONS], Vote votes[SECTIONS][2 * OPTIONS]) {
    Camera *c = &f->camera;
    double height = box.bottom - box.top, xspan = c->span.x * 4, yspan = c->span.y * 4;
    int half = (int)fmin(film.h * .39, film.w * .16);
    int xs[SECTIONS];
    SectionFit job = {c, box, width, factor, half, film, target, pad, guided, xs, sizes, votes};

    parallel_for(SECTIONS, fit_section, &job);
    double theta = c->theta, best = 0, start = 0;
    int n = 0, sign = 0;
    double design[SECTIONS * 2], right[SECTIONS * 2], ratios[SECTIONS];

    for (int phase = 0; phase < 5; phase++) {
        double left = (box.right - width) + (box.left - (box.right - width)) * phase * .25;
        double angle[SECTIONS];
        Spot spots[2][SECTIONS];

        for (int i = 0; i < SECTIONS; i++) {
            double raw = box.left + (xs[i] + .5) * DOWNSAMPLE * factor - .5;

            angle[i] = ((raw - left) / width - .5) * (2 * theta);
            spots[0][i] = catalogue_spot(c, angle[i], false);
            spots[1][i] = catalogue_spot(c, angle[i], true);
        }

        for (int i = 0; i < SECTIONS; i++)
            for (int j = i + 4; j < SECTIONS; j++)
                for (int a = 0; a < sizes[i]; a++)
                    for (int b = 0; b < sizes[j]; b++) {
                        Vote u = votes[i][a], v = votes[j][b];
                        const Spot *across = spots[u.sign < 0];

                        if (u.sign != v.sign || across[i].x == across[j].x)
                            continue;

                        Point slope = mul(sub(v.p, u.p), DOWNSAMPLE / (across[j].x - across[i].x));
                        if (slope.x <= .7 || slope.x >= 1.35 || fabs(slope.y) > .3)
                            continue;

                        int picks[SECTIONS];
                        double score = 0;

                        for (int t = 0; t < SECTIONS; t++) {
                            double step = (across[t].x - across[i].x) / DOWNSAMPLE;
                            Point expected = add(u.p, mul(slope, step));
                            double strength = 0;
                            picks[t] = -1;

                            for (int l = 0; l < sizes[t]; l++) {
                                Vote p = votes[t][l];
                                double d = len2(sub(p.p, expected));
                                if (p.sign != u.sign || d >= 81)
                                    continue;

                                double value = p.score * p.score / (1 + d / 36);
                                if (value > strength) {
                                    strength = value;
                                    picks[t] = l;
                                }
                            }

                            score += strength;
                        }

                        if (score <= best)
                            continue;

                        // A high contrast cluster on one end cannot establish
                        // a pose. Rank only candidates that span the film.
                        int support = 0, first = film.w, last = 0;

                        for (int t = 0; t < SECTIONS; t++)
                            if (picks[t] >= 0) {
                                first = imin(first, xs[t]);
                                last = xs[t];
                                support++;
                            }

                        if (support < 4 || last - first <= film.w * .44)
                            continue;

                        // Penalize drift of the two endpoints relative to
                        // the catalogue axes. As more sections agree, the
                        // observations outweigh the footprint.
                        if (guided) {
                            double dx = (slope.x - 1.) * xspan / fmax(1., 2 * pad.x);
                            double dy = slope.y * xspan / fmax(1., 2 * pad.y);
                            score /= 1. + (dx * dx + dy * dy) / support;
                            if (score <= best)
                                continue;
                        }

                        best = score;
                        start = left;
                        sign = u.sign;
                        n = 0;
                        double peak = 0;

                        for (int t = 0; t < SECTIONS; t++)
                            if (picks[t] >= 0) {
                                Vote win = votes[t][picks[t]];
                                design[n * 2] = across[t].x;
                                design[n * 2 + 1] = 1;
                                Point actual = sub(mul(add(win.p, pt(.5, .5)), DOWNSAMPLE), pad);
                                if (win.score > peak) {
                                    f->anchor = actual;
                                    peak = win.score;
                                }

                                right[n * 2] = actual.x;
                                right[n * 2 + 1] = actual.y;
                                ratios[n] = win.sy * height * cos(angle[t]) /
                                            (factor * yspan * cos(.7 * theta) * across[t].size.y);
                                n++;
                            }
                    }
    }

    if (!n)
        return 0;

    double fit[4];

    fit_linear(design, right, NULL, n, 2, 2, fit);
    double ratio = percentile(ratios, n, .5);

    if (!(fit[0] > .6 && fit[0] < 1.5 && ratio > .6 && ratio < 1.5))
        reject("invalid panorama scale");

    Matrix base = {{fit[0], 0, fit[2] / 4, fit[1], ratio, (fit[3] - ratio * yspan / 2) / 4, 0, 0, 1}};

    c->camera = compose(c->camera, inverse(base));
    c->nadir = project(base, c->nadir);
    c->bounds[0] = start;
    c->bounds[2] = start + width;
    c->flip = sign < 0;

    return n;
}

int match_strip(Frame *f, Bounds box, double width, int factor, Image film, Image target, Point pad) {
    int sizes[SECTIONS] = {0};
    Vote votes[SECTIONS][2 * OPTIONS];
    Camera catalogue = f->camera;
    int n = fit_strip(f, box, width, factor, film, target, pad, false, sizes, votes);

    // Matches found under a footprint prior still need overlap support
    // when fitting the individual windows, even if the prior fills gaps.
    f->guided = 2 * n < SECTIONS;
    if (f->guided) {
        if (!n)
            memset(sizes, 0, sizeof sizes);

        f->camera = catalogue;
        n = fit_strip(f, box, width, factor, film, target, pad, true, sizes, votes);
    }

    if (!n)
        reject("inconsistent panorama landmarks");

    return n;
}

// The whole strip has to fit in one preview. Its factor is part of the
// projection model, so reducing the preview never crops the negative.
int overview_factor(Bounds box, double span) {
    double w = box.right - box.left, h = box.bottom - box.top;

    if (!(span > 0 && isfinite(span) && w >= 1 && h >= 1 && w <= INT_MAX && h <= INT_MAX &&
          h / span <= INT_MAX))
        reject("invalid strip bounds");

    int factor = imax(1, (int)lrint(h / span));

    while (nearbyint(w / factor) * nearbyint(h / factor) > MAX_RASTER_PIXELS)
        factor++;

    return factor;
}

typedef struct {
    Frame *whole;
    const Image *map, *film;
    double bend;
} StripFit;

static void follow_whole(void *arg) {
    StripFit *fit = arg;

    fit->bend = refine_strip(fit->whole, fit->map, fit->film);
}

// Lay the film over the map with the best view so far and correct that view
// from the matches, until the strip hardly gets any straighter. Without
// enough visible ground the sections alone place the strip.
static void straighten_strip(Frame *f, Bounds box, int factor, const Image *film, const Image *map,
                             Point pad) {
    enum { PASSES = 6 };

    Frame whole = *f;
    double bend = INFINITY;

    whole.origin = mul(pad, -1);
    whole.w = map->w * DOWNSAMPLE;
    whole.h = map->h * DOWNSAMPLE;

    for (int pass = 0; pass < PASSES; pass++) {
        Image view[LEVELS];
        StripFit fit = {&whole, map, view, 0};

        for (int i = 0; i < LEVELS; i++)
            view[i] = overlay(&whole.camera, box, factor, film[i], map[i], DOWNSAMPLE >> i, pad);

        if (!survive(follow_whole, &fit))
            return;

        for (int i = 0; i < LEVELS; i++)
            discard(view[i].p);

        f->camera = whole.camera;
        f->parallax = whole.parallax;
        f->steepest = whole.steepest;
        f->strip = whole.strip;
        if (fit.bend > .8 * bend)
            return;

        bend = fit.bend;
    }
}

void find_strip(Frame *f, Bounds box, double width) {
    void *mark = checkpoint();
    Camera *c = &f->camera;
    double xspan = c->span.x * 4, yspan = c->span.y * 4;
    int factor = overview_factor(box, yspan), levels = f->aimed ? LEVELS : 1;
    Image initial = panorama(c, box, factor);
    Image film[LEVELS], target[LEVELS];

    overview_bands(initial, false, levels, film);
    discard(initial.p);
    Point pad = pt(ceil(.06 * xspan / 144) * 144, ceil(.9 * yspan / 144) * 144);

    strip_map(f, pad, levels, target);
    int n = match_strip(f, box, width, factor, film[0], target[0], pad);

    log_line("%s panorama %d of %d sections%s", f->film->id, n, SECTIONS,
             f->guided ? " with footprint guidance" : "");
    if (f->aimed)
        straighten_strip(f, box, factor, film, target, pad);

    if (f->strip.n)
        rewind_keeping(mark, f->strip.a);
    else
        rewind_work(mark);
}
