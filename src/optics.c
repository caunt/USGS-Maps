#include "vision.h"
#include <string.h>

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

Image optical_resolution(Image film, Image target, Image *softness) {
    int w = film.w / PATCH, h = film.h / PATCH;
    Image output = image(film.w, film.h);

    *softness = image(w, h);
    void *mark = checkpoint();
    Image valid = image(w, h), mass = image(w, h);

    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            if (reserved(x, y))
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

    memcpy(output.p, target.p, count_pixels(target) * sizeof(float));
    const double radii[] = {.65, 1.2, 2.2, 4.};
    Image previous = target;

    for (int j = 0; j < 4; j++) {
        Image blurred = image(film.w, film.h);

        gaussian(target, blurred, radii[j], 0, false);
        Image b = detail_level(blurred, valid, mass);

        for (size_t i = 0; i < count_pixels(a); i++)
            a.p[i] = (float)clamp((a.p[i] - wanted.p[i]) / fmaxf(.001f, a.p[i] - b.p[i]), 0, 1);

        Image blend = resize(a, film.w, film.h);

        for (size_t i = 0; i < count_pixels(blurred); i++)
            output.p[i] += (blurred.p[i] - previous.p[i]) * blend.p[i];

        discard(blend.p);
        discard(a.p);
        if (j)
            discard(previous.p);

        previous = blurred;
        a = b;
    }

    discard(previous.p);
    Image amount = resize(*softness, film.w, film.h);

    for (size_t i = 0; i < count_pixels(output); i++)
        output.p[i] = target.p[i] + (output.p[i] - target.p[i]) * amount.p[i];

    rewind_work(mark);

    return output;
}

static Image structure(Image src) {
    Image corners = image(src.w / PATCH, src.h / PATCH);
    void *mark = checkpoint();
    int w = src.w, h = src.h;
    Image gray = image(w, h), energy = image(w, h), floor_image = image(w, h);
    Image dx = image(w, h), dy = image(w, h);

    gaussian(src, gray, .85, 5, false);

    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int l = x ? x - 1 : 1, r = x + 1 < w ? x + 1 : w - 2, t = y ? y - 1 : 1,
                b = y + 1 < h ? y + 1 : h - 2;
            float a = (3 * (*at(gray, r, t) - *at(gray, l, t) + *at(gray, r, b) - *at(gray, l, b)) +
                       10 * (*at(gray, r, y) - *at(gray, l, y))) /
                      32;
            float v = (3 * (*at(gray, l, b) - *at(gray, l, t) + *at(gray, r, b) - *at(gray, r, t)) +
                       10 * (*at(gray, x, b) - *at(gray, x, t))) /
                      32;
            *at(dx, x, y) = a;
            *at(dy, x, y) = v;
            *at(energy, x, y) = a * a + v * v;
        }

    box_filter(energy, floor_image, 17);

    for (int y = 0; y < corners.h; y++)
        for (int x = 0; x < corners.w; x++) {
            double xx = 0, xy = 0, yy = 0;

            for (int j = 0; j < PATCH; j++)
                for (int i = 0; i < PATCH; i++) {
                    int k = (y * PATCH + j) * w + x * PATCH + i;
                    double a = dx.p[k], b = dy.p[k], d = energy.p[k] + .3 * floor_image.p[k] + 2;
                    xx += a * a / d;
                    xy += a * b / d;
                    yy += b * b / d;
                }

            *at(corners, x, y) =
                (float)(.5 * fmax(0, xx + yy - hypot(xx - yy, 2 * xy)) / (PATCH * PATCH));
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
                    if (u * u + v * v > 16)
                        rival = fmax(rival, scores[y * SIDE + x]);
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

static void evaluate(Frame *f, Image film, Image target, const Tree *controls, Costs c, Costs *sharp,
                     Evidence *out, Matches *street) {
    bool powered = out != NULL;
    size_t n = area(c.w, c.h);
    bool *use = temporary(n, sizeof(bool));
    int count = 0;

    for (size_t i = 0; i < n; i++) {
        if (c.origins[i].x < 0)
            continue;

        const float *s = c.values + i * BINS;

        if (s[maximum(s)] <= 0)
            continue;

        Point p = add(f->origin, add(c.origins[i], pt(11.5, 11.5)));
        Neighbour near;

        if (nearest(controls, p, 1, &near) && near.distance * 10 > 150) {
            use[i] = true;
            count++;
        }
    }

    if (count < 30)
        reject("too few independent image blocks");

    float *quality = quality_weights(film, target, &c, use);
    float *reliable = reliability(&c, use, quality);
    Shift *broad = estimate(&c, use, 12, reliable, powered, -1);
    Shift *left = estimate(&c, use, 3.4, NULL, powered, 0),
          *right = estimate(&c, use, 3.4, NULL, powered, 1);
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
        Shift *narrow = estimate(sharp, use, 12, support, true, -1);

        for (size_t i = 0; i < n; i++)
            if (use[i] && !broad[i].ok && narrow[i].ok && length(sub(narrow[i].d, broad[i].d)) <= .35) {
                broad[i] = narrow[i];
                resolved++;
            }

        discard(narrow);
        discard(support);
    }

    if (resolved < 30)
        reject("insufficient independent matches");

    for (size_t i = 0; i < n; i++)
        if (use[i]) {
            Point p = add(f->origin, add(c.origins[i], pt(11.5, 11.5)));
            if (!inside(f->core, p))
                continue;

            if (street) {
                if (broad[i].ok)
                    add_match(street, p, broad[i].d);
            } else {
                int k = out->count++;
                out->p[k] = sensor(f, p);
                out->xy[k] = p;
                out->good[k] = broad[i].ok;
                memcpy(out->score + (size_t)k * BINS, c.values + i * BINS, BINS * sizeof(float));
                if (broad[i].ok) {
                    Point observed = add(p, broad[i].d);
                    out->observed[k] = sensor(f, observed);
                    out->err[k] = residual(f, p, observed);
                }
            }
        }

    discard(use);
    discard(quality);
    discard(reliable);
    discard(broad);
    discard(left);
    discard(right);
}

static Costs copy_costs(Costs c) {
    size_t n = area(c.w, c.h) * BINS;
    float *v = temporary(n, sizeof(float));

    memcpy(v, c.values, n * sizeof(float));
    c.values = v;

    return c;
}

static float vote(float value) {
    return value * sqrtf(fabsf(value));
}

void image_checks(Frame *f, const Tree *controls, Evidence groups[3], Matches *streets) {
    Image film = render(f, 1, false), soft;
    Image target = optical_resolution(film, f->reference, &soft);
    Costs base = measure(target, film, true);
    Image strength = structure(film), corners = structure(target);

    for (size_t i = 0; i < count_pixels(strength); i++)
        strength.p[i] = sqrtf(strength.p[i] * corners.p[i]);

    discard(corners.p);
    Costs street = copy_costs(base);

    balance(street, strength, true);
    evaluate(f, film, target, controls, street, NULL, NULL, streets);
    discard(street.values);
    Costs a = correlate(target, film, 10, PRECISE, true, 10),
          b = correlate(film, target, 10, PRECISE, true, 10);
    size_t blocks = area(a.w, a.h);

    for (size_t i = 0; i < blocks; i++)
        for (int j = 0; j < BINS; j++) {
            size_t k = i * BINS + j;
            a.values[k] = .5f * (a.values[k] + b.values[i * BINS + (BINS - 1 - j)]);
        }

    free_costs(&b);
    Costs joint = correlate(target, film, 10, CORNER, true, 10);

    for (size_t i = 0; i < blocks * BINS; i++)
        joint.values[i] = .5f * joint.values[i] + .25f * (base.values[i] + a.values[i]);

    free_costs(&base);
    Costs wide = correlate(target, film, 10, BROAD, true, 10);

    for (int section = 0; section < 3; section++) {
        Costs votes = copy_costs(joint), sharp = copy_costs(joint);

        for (size_t i = 0; i < blocks; i++)
            for (int j = 0; j < BINS; j++) {
                size_t k = i * BINS + j;
                float v = joint.values[k];
                if (section == 2)
                    v = .75f * v + .25f * a.values[k];

                sharp.values[k] = vote(v);
                votes.values[k] = vote(v + .5f * soft.p[i] * (wide.values[k] - v));
            }

        if (!section) {
            balance(votes, strength, false);

            // Use the same spatial weights when checking the narrower peak.
            for (size_t i = 0; i < blocks; i++) {
                float *src = joint.values + i * BINS;
                int k = maximum(src);
                float raw = vote(src[k] + .5f * soft.p[i] * (wide.values[i * BINS + k] - src[k]));
                float weight = raw != 0 ? votes.values[i * BINS + k] / raw : 0;

                for (int j = 0; j < BINS; j++)
                    sharp.values[i * BINS + j] *= weight;
            }
        }

        evaluate(f, film, target, controls, votes, &sharp, groups + section, NULL);
        discard(votes.values);
        discard(sharp.values);
    }

    free_costs(&a);
    free_costs(&joint);
    free_costs(&wide);
    discard(strength.p);
    discard(soft.p);
    discard(film.p);
    discard(target.p);
}
