#include "vision.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

// Held-out blocks of the given size in pixels take no part. Zero keeps all.
// Negative samples are missing.
Texture filter_texture(Image source, int block, bool multiscale) {
    int w = source.w, h = source.h;
    Image x = image(w, h), mask = image(w, h);

    for (int y = 0; y < h; y++)
        for (int i = 0; i < w; i++) {
            bool held = block && reserved(i / block, y / block);
            float valid = held || *at(source, i, y) < 0 ? 0.f : 1.f;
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

enum { LEVELS = 3, WIDE_PITCH = 2 };

// One band for each of the first steps of the camera fit, from the coarsest.
static void overview_bands(Image source, bool training, int levels, Image *bands) {
    Texture texture = filter_texture(source, training ? PATCH : 0, false);

    for (int i = 0; i < levels; i++) {
        void *mark = checkpoint();

        bands[i] = texture_band(texture, DOWNSAMPLE >> i);
        rewind_keeping(mark, bands[i].p);
    }

    discard(texture.detail.p);
    discard(texture.mask.p);
}

// Texture and brightness of a picture with pixels of 20 m. Fields change
// their texture and water its brightness, but hardly ever both at once.
static void wide_bands(Image source, bool training, Image bands[2]) {
    int block = training ? PATCH / WIDE_PITCH : 0;
    void *mark = checkpoint();
    Texture picture = filter_texture(source, block, false);

    bands[0] = texture_band(picture, DOWNSAMPLE / WIDE_PITCH);
    rewind_keeping(mark, bands[0].p);
    mark = checkpoint();
    picture = (Texture){image(source.w, source.h), image(source.w, source.h)};

    for (int y = 0; y < source.h; y++)
        for (int x = 0; x < source.w; x++)
            if (*at(source, x, y) > 0 && !(block && reserved(x / block, y / block))) {
                *at(picture.detail, x, y) = *at(source, x, y);
                *at(picture.mask, x, y) = 1;
            }

    bands[1] = texture_band(picture, DOWNSAMPLE / WIDE_PITCH);
    rewind_keeping(mark, bands[1].p);
}

static void strip_map(const Frame *frame, Point pad, bool wide, int levels, Image *bands) {
    int w = (int)ceil(frame->camera.span.x * 4 / 144) * 144 + 2 * (int)pad.x;
    int h = (int)ceil(frame->camera.span.y * 4 / 144) * 144 + 2 * (int)pad.y;
    int steps[LEVELS];

    for (int i = 0; i < levels; i++) {
        steps[i] = wide ? DOWNSAMPLE : DOWNSAMPLE >> i;
        bands[i] = image(w / steps[i], h / steps[i]);
    }

    for (int x = 0; x < w; x += 6912) {
        Frame part = *frame;

        part.origin = sub(pt(x, 0), pad);
        part.w = imin(6912, w - x);
        part.h = h;
        Image map = esri(&part, wide ? WIDE_PITCH : 1), reduced[LEVELS];

        if (wide)
            wide_bands(map, true, reduced);
        else
            overview_bands(map, true, levels, reduced);

        discard(map.p);

        for (int i = 0; i < levels; i++) {
            for (int y = 0; y < reduced[i].h; y++)
                memcpy(at(bands[i], x / steps[i], y), at(reduced[i], 0, y),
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
        return 0;

    Matrix base = {{fit[0], 0, fit[2] / 4, fit[1], ratio, (fit[3] - ratio * yspan / 2) / 4, 0, 0, 1}};

    c->camera = compose(c->camera, inverse(base));
    c->nadir = project(base, c->nadir);
    c->bounds[0] = start;
    c->bounds[2] = start + width;
    c->flip = sign < 0;

    return n;
}

// Return the number of sections that agree on a place.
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

    return n;
}

// A turned strip needs room above and below the working plane.
static int strip_margin(const Camera *c) {
    return (int)ceil((.3 * c->span.y + .05 * c->span.x) * 4 / 144) * 144;
}

// Every section scores each shift against the catalogue. The scores along a
// line through the whole strip add up, so no section has to find the place
// alone. Where most of the strip lies under cloud, a run of three clear
// neighbours still stands out, while all fifteen drown them.
enum { STRETCHES = 11, LEANS = 9, TURNS = 5, ZOOMS = 7, POOL = 3, CLEAR = 3 };

typedef struct {
    Image strip, map;    // Both bands of the film on the working plane, and of the map.
    int rows;            // The rows of one band of the film.
    int across, along;   // The largest shift in samples.
    Image fit[SECTIONS]; // Standard deviations above the mean of the section.
    int run;             // The number of neighbouring sections that add up.
    double best[STRETCHES * LEANS];
    int cell[STRETCHES * LEANS], first[STRETCHES * LEANS];
} Survey;

static double middle_of(const Survey *s, int i) {
    return ((i + .5) / SECTIONS - .5) * s->strip.w;
}

static double stretch_of(int k) {
    return .006 * (k % STRETCHES - STRETCHES / 2);
}

static double lean_of(int k) {
    return .006 * (k / STRETCHES - LEANS / 2);
}

static void score_section(int i, void *arg) {
    Survey *s = arg;
    Image strip = s->strip, fit = s->fit[i];
    void *mark = checkpoint();
    double middle = middle_of(s, i) + .5 * strip.w, half = .75 * strip.w / SECTIONS;
    int left = imax(0, (int)(middle - half)), right = imin(strip.w, (int)(middle + half));
    int top = s->rows, bottom = 0;

    if (atomic_load(&app.stop))
        reject("stopped");

    for (int y = 0; y < s->rows; y++)
        for (int x = left; x < right; x++)
            if (*at(strip, x, y) != 0) {
                top = imin(top, y);
                bottom = y + 1;
            }

    if (top >= bottom || left >= right)
        return;

    int w = right - left, h = bottom - top;
    Image scores = image(2 * s->across + 1, 2 * s->along + 1);
    Matcher *m = new_matcher(w + scores.w - 1, h + scores.h - 1, 2);

    matcher_set(m, at(s->map, left, top), s->map.w, count_pixels(s->map) / 2);
    matcher_scores(m, at(strip, left, top), w, h, strip.w, count_pixels(strip) / 2, scores.p, true);
    close_matcher(m);
    gaussian(scores, scores, .7, 0, false);
    double sum = 0, power = 0, n = (double)count_pixels(scores);

    for (size_t k = 0; k < count_pixels(scores); k++) {
        sum += scores.p[k];
        power += (double)scores.p[k] * scores.p[k];
    }

    double mean = sum / n, deviation = sqrt(fmax(0, power / n - mean * mean));

    // Cells overlap by half, so a section may lie a little off the line.
    for (int y = 0; y < fit.h && deviation > 1e-6; y++)
        for (int x = 0; x < fit.w; x++) {
            float top_score = -1;

            for (int v = y * POOL; v < imin(scores.h, (y + 2) * POOL); v++)
                for (int u = x * POOL; u < imin(scores.w, (x + 2) * POOL); u++)
                    top_score = fmaxf(top_score, *at(scores, u, v));

            *at(fit, x, y) = (float)fmin(6, (top_score - mean) / deviation);
        }

    rewind_work(mark);
}

static void add_section(Image total, const Survey *s, int i, int k, float weight) {
    Image fit = s->fit[i];
    double x = middle_of(s, i) / POOL;
    int dx = (int)lrint(stretch_of(k) * x), dy = (int)lrint(lean_of(k) * x);

    for (int v = imax(0, -dy); v < imin(fit.h, fit.h - dy); v++)
        for (int u = imax(0, -dx); u < imin(fit.w, fit.w - dx); u++)
            *at(total, u, v) += weight * *at(fit, u + dx, v + dy);
}

static void add_sections(int k, void *arg) {
    Survey *s = arg;
    void *mark = checkpoint();
    Image total = image(s->fit[0].w, s->fit[0].h);

    s->best[k] = -INFINITY;

    for (int i = 0; i < SECTIONS; i++) {
        add_section(total, s, i, k, 1);
        if (i >= s->run)
            add_section(total, s, i - s->run, k, -1);

        if (i < s->run - 1)
            continue;

        for (int cell = 0; cell < total.w * total.h; cell++)
            if (total.p[cell] > s->best[k]) {
                s->best[k] = total.p[cell];
                s->cell[k] = cell;
                s->first[k] = i - s->run + 1;
            }
    }

    rewind_work(mark);
}

static Image stacked(const Image bands[2]) {
    Image both = image(bands[0].w, 2 * bands[0].h);

    for (int i = 0; i < 2; i++)
        memcpy(at(both, 0, i * bands[0].h), bands[i].p, count_pixels(bands[i]) * sizeof(float));

    return both;
}

static Matrix moved(Point p) {
    return (Matrix){{1, 0, p.x, 0, 1, p.y, 0, 0, 1}};
}

// Keep the best place of a run of sections if it scores better.
static void keep_place(Survey *s, int run, const Camera *c, Matrix rigid, Matrix turn, Position *place) {
    s->run = run;
    parallel_for(STRETCHES * LEANS, add_sections, s);
    int best = 0;

    for (int k = 1; k < STRETCHES * LEANS; k++)
        if (s->best[k] > s->best[best])
            best = k;

    if (s->best[best] <= place->score)
        return;

    int u = s->cell[best] % s->fit[0].w, v = s->cell[best] / s->fit[0].w, first = s->first[best],
        strongest_section = first;
    double top = 0;
    bool inside = true;

    for (int i = first; i < first + run; i++) {
        double x = middle_of(s, i) / POOL;
        int a = u + (int)lrint(stretch_of(best) * x), b = v + (int)lrint(lean_of(best) * x);

        if (a < 0 || b < 0 || a >= s->fit[0].w || b >= s->fit[0].h)
            inside = false;
        else if (*at(s->fit[i], a, b) > top) {
            top = *at(s->fit[i], a, b);
            strongest_section = i;
        }
    }

    // The cell reaches over two pools of samples around its middle.
    Point center = mul(c->span, .5),
          shift =
              mul(pt((u + 1) * POOL - .5 - s->across, (v + 1) * POOL - .5 - s->along), DOWNSAMPLE / 4);
    Matrix slope = compose(moved(center),
                           compose((Matrix){{1 + stretch_of(best), 0, 0, lean_of(best), 1, 0, 0, 0, 1}},
                                   moved(mul(center, -1))));
    // The working plane follows the strip. What is left bends the view.
    Matrix left = compose(inverse(rigid), compose(slope, turn));

    *place = (Position){.camera = *c,
                        .score = s->best[best],
                        .distance = length(shift) * 40,
                        .first = first,
                        .inside = inside};
    place->camera.axis = compose(inverse(compose(moved(shift), rigid)), c->axis);
    place->camera.camera = compose(c->camera, inverse(left));
    place->camera.nadir = project(left, c->nadir);
    place->anchor =
        mul(project(left, add(center, pt(middle_of(s, strongest_section) * DOWNSAMPLE / 4, 0))), 4);
}

// Try one direction and size of the strip.
static void try_turn(const Camera *c, Bounds box, int factor, const Image film[2], Image map, Point pad,
                     double angle, double zoom, Position *whole, Position *part) {
    void *mark = checkpoint();
    Point center = mul(c->span, .5);
    Matrix spin = {{cos(angle), -sin(angle), 0, sin(angle), cos(angle), 0, 0, 0, 1}};
    Matrix size = {{zoom, 0, 0, 0, zoom, 0, 0, 0, 1}};
    Matrix rigid = compose(moved(center), compose(spin, moved(mul(center, -1))));
    Matrix turn = compose(rigid, compose(moved(center), compose(size, moved(mul(center, -1)))));
    Camera turned = *c;

    turned.camera = compose(c->camera, inverse(turn));
    turned.nadir = project(turn, c->nadir);
    int margin = strip_margin(c);
    Survey s = {.map = map, .across = (int)pad.x / DOWNSAMPLE};

    s.along = ((int)pad.y - margin) / DOWNSAMPLE;
    s.rows = map.h / 2 - 2 * s.along;
    Image plane = {map.w - 2 * s.across, s.rows, NULL}, bands[2];

    for (int i = 0; i < 2; i++)
        bands[i] = overlay(&turned, box, factor, film[i], plane, DOWNSAMPLE, pt(0, margin));

    s.strip = stacked(bands);

    for (int i = 0; i < SECTIONS; i++)
        s.fit[i] = image(2 * s.across / POOL, 2 * s.along / POOL);

    parallel_for(SECTIONS, score_section, &s);
    keep_place(&s, SECTIONS, c, rigid, turn, whole);
    keep_place(&s, CLEAR, c, rigid, turn, part);
    rewind_work(mark);
}

static void take_place(Frame *f, const Position *place) {
    f->camera = place->camera;
    f->anchor = place->anchor;
    frame_axes(f);
}

// The film turned the wrong way round fits nowhere, so its best place shows
// what chance can reach. Accept only a place that clearly beats it.
// On 28 films wrong places scored up to 1.16 times as much, right ones at
// least 1.26 times.
//
// The best three sections of each way round go to part. They beat chance too
// easily to be taken as they are.
bool place_strip(Frame *f, Bounds box, double width, int factor, const Image film[2], const Image map[2],
                 Point pad, Position part[2]) {
    void *mark = checkpoint();
    Image both = stacked(map);
    Position place[2] = {{.score = 0}, {.score = 0}};
    double missing = box.right - box.left - width;
    // Unless much of the sweep is missing, it hardly matters which end.
    int phases = missing < -.05 * width ? 5 : 1;

    part[0] = part[1] = (Position){.score = 0};

    for (int k = 0; k < 2 * phases * TURNS * ZOOMS; k++) {
        int way = k % 2, turn = k / 2 % TURNS, zoom = k / 2 / TURNS % ZOOMS,
            phase = k / 2 / TURNS / ZOOMS;
        Camera c = f->camera;

        c.flip = way;
        c.bounds[0] = box.left + missing * (phases > 1 ? phase / 4. : .5);
        c.bounds[2] = c.bounds[0] + width;
        try_turn(&c, box, factor, film, both, pad, .04 * (turn - TURNS / 2),
                 1 + .04 * (zoom - ZOOMS / 2), place + way, part + way);
    }

    rewind_work(mark);
    const Position *best = place + (place[1].score > place[0].score);
    double chance = fmin(place[0].score, place[1].score);

    log_line("Searched %.0f km around the footprint: %.1f at %.1f km%s, %.1f by chance", pad.x / 100,
             best->score, best->distance / 1000, best->inside ? "" : " on the edge", chance);
    if (!best->inside || !(best->score > 1.2 * chance))
        return false;

    take_place(f, best);

    return true;
}

// Solid cloud is burnt out to an even white, the brightest on the film. Its
// frayed outlines would only be mistaken for features of the ground.
static void hide_cloud(Image photo) {
    enum { FRINGE = 8 };

    size_t levels[256] = {0}, seen = 0, brighter = 0;
    int white = 255;

    for (size_t i = 0; i < count_pixels(photo); i++) {
        levels[(int)clamp(photo.p[i], 0, 255)]++;
        seen += photo.p[i] > 0;
    }

    while (white > 0 && (brighter += levels[white]) * 1000 < seen)
        white--;

    Image cloud = image(photo.w, photo.h);

    for (size_t i = 0; i < count_pixels(photo); i++)
        cloud.p[i] = photo.p[i] >= (float)(white - 3) ? 1.f : 0.f;

    box_filter(cloud, cloud, 2 * FRINGE + 1);

    for (size_t i = 0; i < count_pixels(photo); i++)
        if (cloud.p[i] > .01f)
            photo.p[i] = -1;

    discard(cloud.p);
}

typedef struct {
    Frame part;
    Image map[LEVELS], film[LEVELS];
} Closeup;

static void compare(void *arg) {
    Closeup *e = arg;

    confirm_place(&e->part, e->map, e->film);
}

// Look closer at the sections that found a place, and a little around them.
static bool confirmed(const Frame *f, const Position *place, Bounds box, int factor, Texture film) {
    void *mark = checkpoint();
    Closeup e = {.part = *f};
    Frame *part = &e.part;

    part->camera = place->camera;
    frame_axes(part);
    double section = part->camera.span.x * 4 / SECTIONS, height = part->camera.span.y * 4;
    int beside = (int)ceil(.5 * section / 144) * 144, above = (int)ceil(.3 * height / 144) * 144;

    part->origin = pt(floor(place->first * section) - beside, -above);
    part->w = (int)ceil(CLEAR * section / 144) * 144 + 2 * beside;
    part->h = (int)ceil(height / 144) * 144 + 2 * above;
    Texture map = filter_texture(esri(part, WIDE_PITCH), PATCH / WIDE_PITCH, false);

    for (int i = 0; i < LEVELS; i++) {
        int step = DOWNSAMPLE >> i;

        e.map[i] = texture_band(map, step / WIDE_PITCH);
        e.film[i] = overlay(&part->camera, box, factor, texture_band(film, step / WIDE_PITCH), e.map[i],
                            step, mul(part->origin, -1));
    }

    bool same = survive(compare, &e);

    log_line("Sections %d to %d at %.1f km %s", place->first + 1, place->first + CLEAR,
             place->distance / 1000, same ? "show the same ground" : failure_reason());
    rewind_work(mark);

    return same;
}

// The catalogue can be tens of kilometres off. Look ever farther around its
// footprint, on pixels of 20 m.
static void search_wider(Frame *f, Bounds box, double width, int factor) {
    enum { NEAREST = 2000, ROUNDS = 3 };

    void *mark = checkpoint();
    const Camera *c = &f->camera;
    Image photo = panorama(c, box, WIDE_PITCH * factor), film[2];

    hide_cloud(photo);
    wide_bands(photo, false, film);
    discard(photo.p);
    Position part[ROUNDS][2];

    for (int i = 0; i < ROUNDS; i++) {
        void *round = checkpoint();
        double pad = ceil((NEAREST << i) / 144.) * 144;
        Point around_strip = pt(pad, pad + strip_margin(c));
        Image map[2];

        strip_map(f, around_strip, true, 2, map);
        if (place_strip(f, box, width, factor, film, map, around_strip, part[i])) {
            rewind_work(mark);

            return;
        }

        rewind_work(round);
    }

    // Too little of the strip shows ground to stand out from chance. Let the
    // landmarks of its clearest part decide, from the nearest place on.
    photo = panorama(c, box, WIDE_PITCH * factor);
    Texture texture = filter_texture(photo, 0, false);

    for (int i = 0; i < 2 * ROUNDS; i++)
        if (confirmed(f, &part[i / 2][i % 2], box, factor, texture)) {
            take_place(f, &part[i / 2][i % 2]);
            rewind_work(mark);

            return;
        }

    reject("no recognisable ground");
}

// The metres between two places of the same strip, taken in its middle, which
// hardly depends on the size and direction found with them.
static double strip_distance(const Camera *a, const Camera *b, Bounds box) {
    Point raw = pt((box.left + box.right) / 2, (box.top + box.bottom) / 2);
    Point p = out_of_view(a, film_view(a, raw)), q = out_of_view(b, film_view(b, raw));

    return 40 * length(sub(p, project(compose(a->axis, inverse(b->axis)), q)));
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

    strip_map(f, pad, false, levels, target);
    Camera catalogue = *c;
    int n = match_strip(f, box, width, factor, film[0], target[0], pad);

    if (2 * n < SECTIONS) {
        Camera few = *c;
        Point anchor = f->anchor;

        *c = catalogue;
        search_wider(f, box, width, factor);
        Camera found = *c;

        // Sections that agree by chance lie anywhere. Where the whole strip
        // confirms them they measure it more sharply than the wide search,
        // which was at most 1.05 km off in the middle of a strip.
        enum { NEAR = 2000 };

        if (n && few.flip == found.flip && strip_distance(&few, &found, box) < NEAR) {
            *c = few;
            f->anchor = anchor;
            frame_axes(f);
        } else {
            // Correct only the footprint and match the sections there again.
            Point strongest = f->anchor;

            *c = catalogue;
            c->axis = found.axis;
            strip_map(f, pad, false, levels, target);
            n = match_strip(f, box, width, factor, film[0], target[0], pad);
            if (2 * n < SECTIONS) {
                *c = found;
                f->anchor = strongest;
                n = 0;
            }
        }
    }

    if (n)
        log_line("%s panorama %d of %d sections%s", f->film->id, n, SECTIONS,
                 f->guided ? " with footprint guidance" : "");

    if (f->aimed)
        straighten_strip(f, box, factor, film, target, pad);

    if (f->strip.n)
        rewind_keeping(mark, f->strip.a);
    else
        rewind_work(mark);
}
