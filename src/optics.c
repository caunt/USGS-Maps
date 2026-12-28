#include "vision.h"
#include <string.h>

// A film pixel integrates over its footprint (variance 1/12). Bilinear
// reconstruction contributes another 1/6. Match the excess variance on
// the map grid, retaining every sample location and every missing pixel.
void match_aperture(Image map, double ratio) {
    if (!(ratio > 1.))
        return;

    double sigma = .5 * sqrt(ratio * ratio - 1.);
    size_t n = count_pixels(map);
    size_t i = 0;

    while (i < n && map.p[i] > 1.f)
        i++;

    if (i == n) {
        gaussian(map, map, sigma, 0, false);

        return;
    }

    void *mark = checkpoint();
    Image valid = image(map.w, map.h), signal = image(map.w, map.h);

    for (i = 0; i < n; i++)
        if (map.p[i] > 1.f) {
            valid.p[i] = 1.f;
            signal.p[i] = map.p[i];
        }

    gaussian(signal, signal, sigma, 0, false);
    gaussian(valid, valid, sigma, 0, false);

    for (i = 0; i < n; i++)
        if (map.p[i] > 1.f)
            map.p[i] = signal.p[i] / valid.p[i];

    rewind_work(mark);
}

void smooth_coverage(Image source, Image dest, double sigma) {
    gaussian(source, dest, sigma, 0, true);
}

static Image detail_level(Image im, Image valid, Image mass) {
    Image focus = image(valid.w, valid.h);

    for (int y = 0; y < valid.h; y++)
        for (int x = 0; x < valid.w; x++)
            if (*at(valid, x, y) > 0)
                *at(focus, x, y) = patch_focus(im, x, y);

    smooth_coverage(focus, focus, 5.);

    for (size_t i = 0; i < count_pixels(focus); i++)
        focus.p[i] /= fmaxf(.01f, mass.p[i]);

    return focus;
}

Image optical_resolution(Image film, Image target, int spacing, Image *softness) {
    if (!film.p || !target.p || film.w != target.w || film.h != target.h || imin(film.w, film.h) < PATCH)
        reject("invalid optical reference grid");

    int w = film.w / PATCH, h = film.h / PATCH;
    Image output = image(film.w, film.h);

    *softness = image(w, h);
    void *mark = checkpoint();
    Image valid = image(w, h), mass = image(w, h);

    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            if (reserved(x * spacing, y * spacing))
                continue;

            bool full = true;

            for (int j = 0; j < PATCH && full; j++)
                for (int i = 0; i < PATCH; i++)
                    if (*at(film, x * PATCH + i, y * PATCH + j) <= 1) {
                        full = false;
                        break;
                    }

            *at(valid, x, y) = full ? 1.f : 0;
        }

    smooth_coverage(valid, mass, 5);
    Image wanted = detail_level(film, valid, mass), a = detail_level(target, valid, mass);

    for (size_t i = 0; i < count_pixels(a); i++)
        softness->p[i] = (float)clamp(1. - wanted.p[i] / fmaxf(.01f, a.p[i]), 0, .5);

    const double radii[] = {.65, 1.2, 2.2, 4.};
    Image previous = target;
    // Each step needs just its own blur and the previous one.
    Image scales[2] = {image(film.w, film.h), image(film.w, film.h)};

    for (int j = 0; j < 4; j++) {
        Image blurred = scales[j % 2];

        gaussian(target, blurred, radii[j], 0, false);
        Image b = detail_level(blurred, valid, mass);

        for (size_t i = 0; i < count_pixels(a); i++)
            a.p[i] = (float)clamp((a.p[i] - wanted.p[i]) / fmaxf(.001f, a.p[i] - b.p[i]), 0, 1);

        blend_levels(a, output, j ? output : target, previous, blurred);
        discard(a.p);
        previous = blurred;
        a = b;
    }

    blend_levels(*softness, output, target, target, output);
    rewind_work(mark);

    return output;
}

static Image structure(Image src) {
    Image corners = image(src.w / PATCH, src.h / PATCH);
    void *mark = checkpoint();
    int w = src.w, h = src.h, next = 0;

    // The vertical mean needs the next R+1 rows before emitting this row.
    enum { SIZE = 17, R = SIZE / 2, DEPTH = R + 2 };

    Image gray = image(w, h), dx = image(w, DEPTH), dy = image(w, DEPTH);
    Image sums = image(w, 2 * R + 2);
    float *row = temporary(w, sizeof(float));
    double *means = temporary(w, sizeof(double));

    typedef struct {
        double xx, xy, yy;
    } Tensor;

    // One running structure tensor per patch in the current row.
    Tensor *tensors = temporary(corners.w, sizeof *tensors);

    gaussian(src, gray, .85, 5, false);

    for (int y = 0; y < corners.h * PATCH; y++) {
        for (; next <= y + R + 1 && next < h; next++) {
            float *gx = at(dx, 0, next % DEPTH), *gy = at(dy, 0, next % DEPTH);

            for (int x = 0; x < w; x++) {
                int l = x ? x - 1 : 1, r = x + 1 < w ? x + 1 : w - 2, t = next ? next - 1 : 1,
                    b = next + 1 < h ? next + 1 : h - 2;
                float a = (3 * (*at(gray, r, t) - *at(gray, l, t) + *at(gray, r, b) - *at(gray, l, b)) +
                           10 * (*at(gray, r, next) - *at(gray, l, next))) /
                          32;
                float v = (3 * (*at(gray, l, b) - *at(gray, l, t) + *at(gray, r, b) - *at(gray, r, t)) +
                           10 * (*at(gray, x, b) - *at(gray, x, t))) /
                          32;

                gx[x] = a;
                gy[x] = v;
                row[x] = a * a + v * v;
            }

            box_sum(row, at(sums, 0, next % sums.h), w, R);
        }

        box_mean(sums, means, row, y, h, SIZE);
        const float *gx = at(dx, 0, y % DEPTH), *gy = at(dy, 0, y % DEPTH);

        for (int x = 0; x < corners.w; x++) {
            Tensor t = tensors[x];

            for (int i = x * PATCH; i < (x + 1) * PATCH; i++) {
                double a = gx[i], b = gy[i], d = (gx[i] * gx[i] + gy[i] * gy[i]) + .3 * row[i] + 2;

                t.xx += a * a / d;
                t.xy += a * b / d;
                t.yy += b * b / d;
            }

            if ((y + 1) % PATCH == 0) {
                *at(corners, x, y / PATCH) =
                    (float)(.5 * fmax(0, t.xx + t.yy - hypot(t.xx - t.yy, 2 * t.xy)) / (PATCH * PATCH));
                t = (Tensor){0};
            }

            tensors[x] = t;
        }
    }

    rewind_work(mark);

    return corners;
}

static int maximum(const float *s) {
    int index = 0;

    for (int i = 1; i < BINS; i++)
        if (s[i] > s[index])
            index = i;

    return index;
}

static void balance(Costs cost, Image strength, bool streets) {
    void *mark = checkpoint();
    Image mask = image(cost.w, cost.h), weight = image(cost.w, cost.h);

    for (int i = 0; i < cost.w * cost.h; i++) {
        if (cost.origins[i].x < 0)
            continue;

        const float *scores = cost.values + (size_t)i * BINS;
        int j = maximum(scores);

        if (scores[j] <= 0)
            continue;

        mask.p[i] = 1;
        if (streets) {
            double rival = -2;

            for (int y = 0; y < SIDE; y++)
                for (int x = 0; x < SIDE; x++) {
                    int u = x - j % SIDE, v = y - j / SIDE;
                    if (scores[y * SIDE + x] > rival && u * u + v * v > 16)
                        rival = scores[y * SIDE + x];
                }

            double detail = clamp((scores[j] - rival) / .25, .2, 1);

            weight.p[i] = (float)sqrt(clamp(strength.p[i], .028, .2) * detail);
        } else
            weight.p[i] = sqrtf(.028f + strength.p[i]);
    }

    Image sum = image(cost.w, cost.h);

    smooth_coverage(mask, mask, 3.4);
    smooth_coverage(weight, sum, 3.4);

    for (int i = 0; i < cost.w * cost.h; i++) {
        if (cost.origins[i].x < 0)
            continue;

        float value = weight.p[i] * mask.p[i] / fmaxf(sum.p[i], streets ? .0001f : .000001f);
        float *s = cost.values + (size_t)i * BINS;

        for (int j = 0; j < BINS; j++)
            s[j] *= value;
    }

    rewind_work(mark);
}

static bool inside(Bounds b, Point p) {
    return p.x >= b.left && p.y >= b.top && p.x < b.right && p.y < b.bottom;
}

double residual(const Frame *f, Point p, Point q) {
    Point d = sub(camera_point(&f->camera, p), camera_point(&f->camera, q));
    const double *g = f->ground.v;

    return hypot(d.x * g[0] + d.y * g[1], d.x * g[3] + d.y * g[4]) /
           cosh(project(f->ground, p).y / EARTH);
}

// The same error as a vector, east and north, from p to q.
Point displacement(const Frame *f, Point p, Point q) {
    Point d = sub(camera_point(&f->camera, q), camera_point(&f->camera, p));
    const double *g = f->ground.v;

    return mul(pt(d.x * g[0] + d.y * g[1], d.x * g[3] + d.y * g[4]),
               1. / cosh(project(f->ground, p).y / EARTH));
}

static Costs score_buffer(Costs c) {
    c.values = temporary(area(c.w, c.h) * BINS, sizeof(float));

    return c;
}

// Add the votes of 10 m pixels to those of 5 m pixels, on the finer grid.
// Fine contours are precise, and wide shapes outweigh their false matches.
static Costs add_evidence(Costs fine, Costs wide) {
    Costs sum = score_buffer(fine);

    for (size_t i = 0; i < area(fine.w, fine.h); i++) {
        if (fine.origins[i].x < 0)
            continue;

        float near[BINS];

        halve_shifts(wide.values + i * BINS, near);

        for (size_t j = 0; j < BINS; j++)
            sum.values[i * BINS + j] = fine.values[i * BINS + j] + .5f * near[j];
    }

    return sum;
}

// The 10 m pixels decide which blocks match. Where both sizes together have
// a clear peak as well, it tells the position more precisely.
static void refine_matches(const bool *use, const float *reliable, Costs c, Shift *moves) {
    void *mark = checkpoint();
    const Shift *broad = estimate(&c, use, 12, reliable, true, -1, NULL);
    const Shift *left = estimate(&c, use, 3.4, NULL, true, 0, NULL),
                *right = estimate(&c, use, 3.4, NULL, true, 1, NULL);

    for (size_t i = 0; i < area(c.w, c.h); i++) {
        if (!use[i] || !moves[i].ok || !broad[i].ok)
            continue;

        Point d = broad[i].d;
        double distance = length(sub(left[i].d, right[i].d));

        if (distance <= .35) {
            Point fine = mul(add(left[i].d, right[i].d), .5);

            d = add(d, mul(sub(fine, d), 1. / (1 + pow(distance / .25, 2))));
        }

        moves[i].d = mul(d, .5);
    }

    rewind_work(mark);
}

static Shift *resolve(const Frame *f, const bool *use, int count, const float *quality,
                      const float *reliable, Costs c, const Costs *sharp, bool powered) {
    void *mark = checkpoint();
    size_t n = area(c.w, c.h);
    Shift *broad = estimate(&c, use, 12, reliable, powered, -1, NULL);
    Shift *left = estimate(&c, use, 3.4, NULL, powered, 0, NULL),
          *right = estimate(&c, use, 3.4, NULL, powered, 1, NULL);
    int resolved = 0;

    for (size_t i = 0; i < n; i++)
        if (use[i]) {
            double distance = length(sub(left[i].d, right[i].d));
            if (left[i].ok && right[i].ok && distance <= .35) {
                double confidence = broad[i].ok ? 1. / (1 + pow(distance / .25, 2)) : 1;
                Point fine = mul(add(left[i].d, right[i].d), .5);
                broad[i].d = add(broad[i].d, mul(sub(fine, broad[i].d), confidence));
                broad[i].ok = true;
            }

            resolved += broad[i].ok;
        }

    if (sharp && resolved < count) {
        float *support = reliability(sharp, use, quality);
        Shift *narrow = estimate(sharp, use, 12, support, true, -1, broad);

        for (size_t i = 0; i < n; i++)
            if (use[i] && !broad[i].ok && narrow[i].ok && length(sub(narrow[i].d, broad[i].d)) <= .35) {
                broad[i] = narrow[i];
                resolved++;
            }
    }

    if (resolved < 30) {
        double peak = 0, separation = 0;

        for (size_t i = 0; i < n; i++)
            if (use[i]) {
                peak += broad[i].peak;
                separation += broad[i].separation;
            }

        reject(
            "insufficient independent matches (%d/%d %s at %.0f,%.0f, mean peak %.3f separation %.3f)",
            resolved, count, powered ? "image" : "road context", f->origin.x, f->origin.y, peak / count,
            separation / count);
    }

    rewind_keeping(mark, broad);

    return broad;
}

static void evaluate(const Frame *f, const bool *eligible, const float *quality, Costs c,
                     const Costs *sharp, const Costs *fine, const Costs *wide, Evidence *out,
                     Matches streets[2]) {
    size_t n = area(c.w, c.h);
    bool *use = temporary(n, sizeof(bool));
    int count = 0;

    for (size_t i = 0; i < n; i++) {
        if (!eligible[i])
            continue;

        const float *s = c.values + i * BINS;

        for (int j = 0; j < BINS; j++)
            if (s[j] > 0) {
                use[i] = true;
                count++;
                break;
            }
    }

    if (count < 30)
        reject("too few independent image blocks (%d at %.0f,%.0f)", count, f->origin.x, f->origin.y);

    Shift *moves[2];
    float *reliable = reliability(&c, use, quality);

    for (int pass = 0; pass < 2; pass++)
        moves[pass] = resolve(f, use, count, quality, reliable, c, sharp, out != NULL);

    Costs sum = {0};

    if (fine) {
        sum = add_evidence(*fine, *wide);

        // Without the zeros of blocks that have no pixels, chance peaks
        // pass more often. Lower scores keep them as rare as with the zeros.
        // An area compares them only with each other, whatever their scale.
        for (size_t i = 0; i < n * BINS; i++)
            sum.values[i] *= .87f;

        for (int pass = 0; pass < 2; pass++)
            refine_matches(use, reliable, sum, moves[pass]);
    }

    discard(reliable);

    for (size_t i = 0; i < n; i++) {
        if (!use[i])
            continue;

        Point p = add(f->origin, add(c.origins[i], pt(11.5, 11.5)));

        if (!inside(f->core, p))
            continue;

        int k = 0;

        if (out) {
            k = out->count++;
            out->p[k] = sensor(f, p);
            out->xy[k] = p;
            memcpy(out->score + (size_t)k * BINS, c.values + i * BINS, BINS * sizeof(float));

            if (fine)
                memcpy(out->fine + (size_t)k * BINS, sum.values + i * BINS, BINS * sizeof(float));
            else
                halve_shifts(c.values + i * BINS, out->fine + (size_t)k * BINS);
        }

        for (int pass = 0; pass < 2; pass++) {
            Shift move = moves[pass][i];

            if (!move.ok)
                continue;

            if (out) {
                Observations *data = &out->pass[pass];
                Point observed = add(p, move.d);

                data->good[k] = true;
                data->observed[k] = sensor(f, observed);
                data->err[k] = residual(f, p, observed);
                data->offset[k] = displacement(f, p, observed);
            } else
                add_match(&streets[pass], p, move.d);
        }
    }

    if (fine)
        discard(sum.values);

    discard(use);
    discard(moves[0]);
    discard(moves[1]);
}

static float vote(float value) {
    return value * sqrtf(fabsf(value));
}

// Each earlier step matched at a single pixel size. Fine contours can still
// show a drift that wide pixels miss, and wide shapes can outweigh a false
// match of fine ones. Add up both on the training blocks, around each place
// in two halves that share no block. Half their difference is the noise of
// their mean, and only the motion above it moves the camera. The wide shapes
// gather the edges of the fine pixels, because forest shifts the outlines
// that 10 m pixels see.
void settle_drift(Frame *f, Point *delta) {
    if (!f->detail.p)
        return;

    void *mark = checkpoint();
    Image photo = render(f, .5, false);

    match_contrast(photo, f->detail, 2 * PATCH);
    Costs c = correlate(f->detail, photo, 5, PRECISE, false, 10);
    Costs wide = gathered_scores(f->detail, photo);
    bool *use = training_mask(&c);

    for (size_t i = 0; i < area(c.w, c.h) * BINS; i++) {
        c.values[i] = vote(c.values[i]);
        wide.values[i] = vote(wide.values[i]);
    }

    c = add_evidence(c, wide);

    Shift *half[2];

    for (int side = 0; side < 2; side++)
        half[side] = estimate(&c, use, 8., NULL, true, side, NULL);

    Matches drift = {0};

    for (int y = 0; y < c.h; y++)
        for (int x = 0; x < c.w; x++) {
            int i = y * c.w + x;
            Shift a = half[0][i], b = half[1][i];
            double noise = len2(sub(a.d, b.d)), power = len2(add(a.d, b.d));

            // A flat or empty score has no position. Neither has a peak far
            // beyond any drift that the earlier steps could have left.
            if (!use[i] || a.peak <= 0 || b.peak <= 0 || power > SIDE * SIDE / 4.)
                continue;

            add_match(&drift, pt((x + .5) * PATCH - .5, (y + .5) * PATCH - .5),
                      mul(add(a.d, b.d), .25 * fmax(0., 1. - noise / fmax(1e-12, power))));
        }

    if (drift.n >= NEAREST_CONTROLS) {
        const Grid *g = &f->camera.grid;
        Point *motion = smooth_motion(&drift, g, 85.);

        for (int i = 0; i < g->w * g->h; i++)
            delta[i] = mul(motion[i], 10.);
    }

    rewind_work(mark);
}

Evidence new_evidence(size_t capacity) {
    Evidence e = {.p = scratch_array(capacity, sizeof(Point)),
                  .xy = scratch_array(capacity, sizeof(Point)),
                  .score = scratch_array(capacity, BINS * sizeof(float)),
                  .fine = scratch_array(capacity, BINS * sizeof(float))};

    for (int pass = 0; pass < 2; pass++) {
        Observations *data = &e.pass[pass];

        data->observed = scratch_array(capacity, sizeof(Point));
        data->offset = scratch_array(capacity, sizeof(Point));
        data->err = scratch_array(capacity, sizeof(double));
        data->good = temporary(capacity, sizeof(bool));
    }

    return e;
}

Costs joint_scores(Costs base, DetailScores detail) {
    size_t blocks = area(base.w, base.h);
    Costs joint = base;

    joint.values = detail.corners;

    for (size_t i = 0; i < blocks; i++) {
        if (joint.origins[i].x < 0)
            continue;

        for (int j = 0; j < BINS; j++) {
            size_t k = i * BINS + j;

            joint.values[k] = .5f * joint.values[k] + .25f * (base.values[k] + detail.symmetric[k]);
        }
    }

    return joint;
}

void image_checks(const Frame *f, const Tree *controls, Evidence groups[3], Matches streets[2]) {
    Image film = render(f, 1, false), soft;
    Image target = optical_resolution(film, f->reference, 1, &soft);
    Image strength = structure(film), corners = structure(target);

    for (size_t i = 0; i < count_pixels(strength); i++)
        strength.p[i] = sqrtf(strength.p[i] * corners.p[i]);

    discard(corners.p);
    DetailScores detail;
    Costs base = measure(target, film, 10, true, &detail);
    size_t blocks = area(base.w, base.h);
    // All four views share the patch locations and original pixels. Only
    // their correlation scores and the resulting matches differ.
    bool *eligible = temporary(blocks, sizeof(bool));

    for (size_t i = 0; i < blocks; i++) {
        if (base.origins[i].x < 0)
            continue;

        Point p = add(f->origin, add(base.origins[i], pt(11.5, 11.5)));
        Neighbour near;

        eligible[i] = nearest(controls, p, 1, &near) && near.distance * 10 > 150;
    }

    float *quality = quality_weights(film, target, &base, eligible);

    Costs joint = joint_scores(base, detail);

    balance(base, strength, true);
    evaluate(f, eligible, quality, base, NULL, NULL, NULL, NULL, streets);
    discard(base.values);
    Costs wide = rescore(joint, target, film, BROAD), detail_votes = {0}, shaded = {0};

    if (f->detail.p) {
        Image photo = render(f, .5, false);

        match_contrast(photo, f->detail, 2 * PATCH);
        detail_votes = correlate(f->detail, photo, 5, PRECISE, true, 10);
        // Pixels of 10 m smear the edge of a black shadow into the ground
        // beside it, and that shifts their outlines. There the wide shapes
        // gather the edges of the fine pixels, as in the last steps of the fit.
        shaded = shaded_patches(joint, f->detail, 2);
        shaded = rescore(shaded, f->detail, photo, GATHERED);
        discard(photo.p);

        for (size_t i = 0; i < blocks * BINS; i++) {
            detail_votes.values[i] = vote(detail_votes.values[i]);
            shaded.values[i] = vote(shaded.values[i]);
        }
    }

    for (int section = 0; section < 3; section++) {
        Costs votes = score_buffer(joint), sharp = score_buffer(joint), shapes = score_buffer(joint);
        float *weight = temporary(blocks, sizeof(float));

        for (size_t i = 0; i < blocks; i++) {
            if (joint.origins[i].x < 0)
                continue;

            weight[i] = 1;

            for (int j = 0; j < BINS; j++) {
                size_t k = i * BINS + j;
                float v = joint.values[k];

                if (section == 2)
                    v = .75f * v + .25f * detail.symmetric[k];

                sharp.values[k] = vote(v);
                votes.values[k] = vote(v + .5f * soft.p[i] * (wide.values[k] - v));
            }
        }

        if (!section) {
            balance(votes, strength, false);

            // Use the same spatial weights when checking the narrower peak.
            for (size_t i = 0; i < blocks; i++) {
                if (joint.origins[i].x < 0)
                    continue;

                float *src = joint.values + i * BINS;
                int k = maximum(src);
                float raw = vote(src[k] + .5f * soft.p[i] * (wide.values[i * BINS + k] - src[k]));

                weight[i] = raw != 0 ? votes.values[i * BINS + k] / raw : 0;

                for (int j = 0; j < BINS; j++)
                    sharp.values[i * BINS + j] *= weight[i];
            }
        }

        for (size_t i = 0; i < blocks; i++) {
            bool black = shaded.origins && shaded.origins[i].x >= 0;

            for (size_t k = i * BINS; k < (i + 1) * BINS; k++)
                shapes.values[k] = black ? weight[i] * shaded.values[k] : votes.values[k];
        }

        evaluate(f, eligible, quality, votes, &sharp, detail_votes.values ? &detail_votes : NULL,
                 &shapes, groups + section, NULL);
        discard(votes.values);
        discard(sharp.values);
        discard(shapes.values);
        discard(weight);
    }

    discard(quality);
    discard(eligible);
    discard(detail.symmetric);
    free_costs(&joint);
    free_costs(&wide);
    free_costs(&detail_votes);
    free_costs(&shaded);
    discard(strength.p);
    discard(soft.p);
    discard(film.p);
    discard(target.p);
}
