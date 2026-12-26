#include "vision.h"
#include <stdlib.h>
#include <string.h>

static Image normalized(Image signal, Image weight, double sigma, double minimum) {
    int w = signal.w, h = signal.h;
    Image output = image(w, h);
    void *mark = checkpoint();
    Image blurred = image(w, h), mass = image(w, h), energy = image(w, h);

    gaussian(signal, blurred, sigma, 0, false);
    gaussian(weight, mass, sigma, 0, false);

    for (size_t k = 0; k < count_pixels(signal); k++) {
        float v = signal.p[k] - weight.p[k] * blurred.p[k] / fmaxf(mass.p[k], .001f);

        output.p[k] = v;
        energy.p[k] = v * v;
    }

    gaussian(energy, energy, sigma, 0, false);

    for (size_t k = 0; k < count_pixels(output); k++)
        output.p[k] = (float)clamp(output.p[k] / sqrt(minimum + energy.p[k]), -2, 2);

    rewind_work(mark);

    return output;
}

static Image contrast(Image src, int w, int h, int pitch) {
    Image x = image(src.w, src.h), valid = image(src.w, src.h);

    for (int j = 0; j < src.h; j++)
        for (int i = 0; i < src.w; i++) {
            int k = j * src.w + i;
            if (!reserved(i * pitch / 24, j * pitch / 24) && src.p[k] > 1) {
                x.p[k] = src.p[k];
                valid.p[k] = 1;
            }
        }

    Image values = resize(x, w, h), weights = resize(valid, w, h);

    discard(x.p);
    discard(valid.p);
    Image used = image(w, h);

    for (int y = 0; y < h; y++)
        for (int i = 0; i < w; i++) {
            bool enough = true;

            for (int v = imax(0, y - 1); v <= imin(h - 1, y + 1); v++)
                for (int u = imax(0, i - 1); u <= imin(w - 1, i + 1); u++)
                    if (*at(weights, u, v) <= .27f)
                        enough = false;

            *at(used, i, y) = enough ? 1 : 0;
            *at(values, i, y) = enough ? *at(values, i, y) / fmaxf(.1f, *at(weights, i, y)) : 0;
        }

    Image output = normalized(values, used, 4, 6);

    for (size_t k = 0; k < count_pixels(output); k++)
        output.p[k] = (float)clamp(output.p[k], -1.8, 1.8);

    discard(values.p);
    discard(weights.p);
    discard(used.p);

    return output;
}

static Image band(Image a, int step) {
    Image valid = image(a.w, a.h);

    for (size_t i = 0; i < count_pixels(a); i++)
        valid.p[i] = a.p[i] > 1 ? 1.f : 0.f;

    Image weight = reduce_image(valid, step), signal = reduce_image(a, step);
    // Match the spatial bandwidth of the scanned negative. Blur the
    // training signal and its support together so holes have no contrast.
    Image den = image(signal.w, signal.h);

    gaussian(signal, signal, 1.1, 0, false);
    gaussian(weight, den, 1.1, 0, false);

    for (size_t k = 0; k < count_pixels(signal); k++)
        signal.p[k] *= weight.p[k] / fmaxf(.001f, den.p[k]);

    discard(den.p);
    Image result = normalized(signal, weight, 3, 5);

    discard(weight.p);
    discard(signal.p);
    discard(valid.p);

    return result;
}

static Image training(Image image_in, int pitch, int step) {
    Image result = reduce_image(image_in, step);

    for (int y = 0; y < result.h; y++)
        for (int x = 0; x < result.w; x++)
            if (reserved(x * step * pitch / 24, y * step * pitch / 24))
                *at(result, x, y) = 0;

    return result;
}

static Matrix orientation(Image ref, Image photo, int pitch, double aspect) {
    int w = 220, h = imax(1, (int)lrint((double)w * photo.h / photo.w)),
        m = imax(1, (int)lrint(w / aspect)), pad = w / 5;
    Image a = contrast(ref, w, h, pitch), b = contrast(photo, w, m, pitch);
    Image search = image(w + 2 * pad, h + 2 * pad);

    for (int y = 0; y < h; y++)
        memcpy(at(search, pad, pad + y), at(a, 0, y), (size_t)w * sizeof(float));

    Matcher *fft = new_matcher(search.w, search.h, 1);

    matcher_set(fft, search.p, search.w, count_pixels(search));
    Matrix best = identity();
    double strength = 0;
    Image scores = image(pad * 2 + 1, pad * 2 + 1);

    for (int angle = 0; angle < 360 && !atomic_load(&app.stop); angle += 2) {
        for (int k = 0; k <= 15; k++) {
            double scale = .60 + .04 * k, c = cos(angle * M_PI / 180) * scale,
                   s = sin(angle * M_PI / 180) * scale;
            double cx = (w - 1) * .5, cy = (m - 1) * .5;
            Matrix mat = {
                {c, s, (1 - c) * cx - s * cy, -s, c, s * cx + (1 - c) * cy + (h - m) * .5, 0, 0, 1}};
            Image pattern = warp_image(b, inverse(mat), w, h);

            matcher_scores(fft, pattern.p, w, h, w, count_pixels(pattern), scores.p, false);
            int j = 0;

            for (int i = 1; i < scores.w * scores.h; i++)
                if (scores.p[i] > scores.p[j])
                    j = i;

            double sum = 0;

            for (size_t i = 0; i < count_pixels(pattern); i++)
                sum += pattern.p[i] * pattern.p[i];

            double merit = scores.p[j] / fmax(1., sqrt(sum));

            // The reference grid follows the footprint's principal axes.
            // Prefer a centered, similarly sized exposure among competing peaks.
            double tilt = fmin(fabs(s), fabs(c));
            double expected =
                fabs(c) >= fabs(s) ? fmin(1., (double)h / m) : fmin((double)w / m, (double)h / w);
            double size_error = scale - expected;
            double offset = len2(pt(j % scores.w - pad, j / scores.w - pad)) / (w * (double)w);

            merit /= 1. + 3 * (tilt * tilt + size_error * size_error + 3 * offset);
            if (merit > strength) {
                mat.v[2] += j % scores.w - pad;
                mat.v[5] += j / scores.w - pad;
                best = mat;
                strength = merit;
            }

            discard(pattern.p);
        }
    }

    close_matcher(fft);
    if (strength <= 0 || atomic_load(&app.stop))
        reject("cannot estimate camera orientation");

    Matrix model = compose(resize_map(photo.w, photo.h, w, m),
                           compose(inverse(best), resize_map(w, h, photo.w, photo.h)));
    int finest = imax(6, (60 + pitch - 1) / pitch);
    int steps[] = {imax(12, finest + 4), imax(8, finest + 2), finest};

    for (int k = 0; k < 3; k++) {
        int step = steps[k];

        w = photo.w / step;
        h = photo.h / step;
        a = contrast(ref, w, h, pitch);
        b = contrast(photo, w, h, pitch);
        Matrix size = resize_map(photo.w, photo.h, w, h);
        Matrix tr = compose(inverse(size), compose(model, size));
        Image aligned = warp_image(b, tr, w, h);
        Matches m0 = patches(a, aligned, 10, .85, 16);

        for (int j = 0; j < m0.n; j++)
            m0.a[j].d = project(tr, m0.a[j].d);

        bool *mask = temporary((size_t)m0.n, sizeof(bool));
        Matrix fit;
        int n = robust_fit(m0, HOMOGRAPHY, 4., 10000, &fit, mask);

        if (n < 15 || n * 2 <= m0.n)
            reject("inconsistent camera orientation");

        model = compose(size, compose(fit, inverse(size)));
    }

    return model;
}

static Matches match_band(Image a, Image b, int width, int height, Matrix model, int stride) {
    Matrix scale = resize_map(width, height, a.w, a.h);
    Matrix tr = compose(inverse(scale), compose(model, scale));
    Image aligned = warp_image(b, tr, a.w, a.h);
    Matches pairs = patches(a, aligned, stride, .85 * 2 / 3, 16);

    for (int i = 0; i < pairs.n; i++) {
        pairs.a[i].p = project(scale, pairs.a[i].p);
        pairs.a[i].d = project(model, project(scale, pairs.a[i].d));
    }

    discard(aligned.p);
    discard(a.p);
    discard(b.p);

    return pairs;
}

// Perspective can stretch the two axes differently across a wide region.
// Charge the affine fit for its two additional parameters and compare
// both models on all the same measurements, capping outliers at the
// original inlier radius.
int camera_plane(Matches pairs, double tolerance, Matrix *result, bool *mask) {
    int count = robust_fit(pairs, SIMILARITY, tolerance, 5000, result, mask);
    bool *inliers = temporary(pairs.n, sizeof(bool));
    Matrix plane = identity();
    int n = robust_fit(pairs, AFFINE, tolerance, 5000, &plane, inliers);
    const double *m = plane.v;
    double det = m[0] * m[4] - m[1] * m[3];

    if (n >= 15 && n >= count && det > .5 && det < 1.65) {
        double simple = 0, affine = 0;

        for (int i = 0; count >= 15 && i < pairs.n; i++) {
            Match match = pairs.a[i];

            simple += fmin(tolerance * tolerance, len2(sub(project(*result, match.p), match.d)));
            affine += fmin(tolerance * tolerance, len2(sub(project(plane, match.p), match.d)));
        }

        // Two coordinates per pair, with the Bayesian information penalty.
        if (count < 15 || affine < simple * exp(-log(2. * pairs.n) / pairs.n)) {
            *result = plane;
            memcpy(mask, inliers, (size_t)pairs.n * sizeof(bool));
            count = n;
        }
    }

    discard(inliers);

    return count;
}

Matches local_pose(const Frame *f, Image ref, Image film, Matrix *pose) {
    *pose = identity();
    if (imin(f->w, f->h) < 1800) {
        Matches ties = landmarks(ref, film, GROUND);
        bool *mask = temporary((size_t)ties.n, sizeof(bool));
        int n = robust_fit(ties, SIMILARITY, 6., 5000, pose, mask);

        if (n < 15)
            reject("insufficient frame landmarks");

        int count = 0;

        for (int j = 0; j < ties.n; j++)
            if (mask[j])
                ties.a[count++] = ties.a[j];

        ties.n = count;

        return ties;
    }

    // Landmarks near an exposure boundary may all lie on the same line.
    // Include adjacent terrain in the camera measurement, at the 60 m
    // sampling pitch. The finer measurements still cover the original core.
    Frame view = *f;
    const double margin = 2 * 72 * 4 * 6;

    view.origin =
        pt(fmax(f->extent.left, f->origin.x - margin), fmax(f->extent.top, f->origin.y - margin));
    view.w = (int)(fmin(f->extent.right, f->origin.x + f->w + margin) - view.origin.x);
    view.h = (int)(fmin(f->extent.bottom, f->origin.y + f->h + margin) - view.origin.y);
    Image target, source;

    if (!ref.p || view.w > f->w || view.h > f->h) {
        Image photo = render(&view, 6, false), map = esri(&view, 6);

        target = training(map, 6, 1);
        source = training(photo, 6, 1);
        discard(map.p);
        discard(photo.p);
    } else {
        target = training(ref, 1, 6);
        source = training(film, 1, 6);
    }

    Matches current = {0};

    for (int step = 4; step >= 1; step--) {
        int samples = imin(10, imax(2, (imin(target.w, target.h) / step - 72) / 32));

        current = match_band(band(target, step), band(source, step), view.w, view.h, *pose, samples);
        bool *mask = temporary((size_t)current.n, sizeof(bool));

        double tolerance = step * step * 6.;
        int support = f->camera.base.v ? robust_fit(current, SIMILARITY, tolerance, 5000, pose, mask)
                                       : camera_plane(current, tolerance, pose, mask);

        if (support < 15)
            reject("inconsistent image landmarks (scale %d, %d candidates)", step, current.n);

        int n = 0;

        for (int i = 0; i < current.n; i++)
            if (mask[i])
                current.a[n++] = current.a[i];

        current.n = n;
    }

    Point shift = sub(view.origin, f->origin);
    Matrix move = {{1, 0, shift.x, 0, 1, shift.y, 0, 0, 1}};

    *pose = compose(move, compose(*pose, inverse(move)));

    for (int i = 0; i < current.n; i++) {
        current.a[i].p = add(current.a[i].p, shift);
        current.a[i].d = add(current.a[i].d, shift);
    }

    return current;
}

static Matches terrain_ties(Image ref, Image film, int pitch, Matrix *pose) {
    Image target = training(ref, pitch, 1), source = training(film, pitch, 1);
    Matches current = {0};

    for (int step = 3; step; step--) {
        current = match_band(band(target, step), band(source, step), ref.w, ref.h, *pose, 20);
        if (step > 1) {
            bool *mask = temporary((size_t)current.n, sizeof(bool));

            if (robust_fit(current, HOMOGRAPHY, 3 * step, 8000, pose, mask) < 30)
                reject("insufficient camera controls");
        }
    }

    int n = 0;

    for (int i = 0; i < current.n; i++)
        if (length(sub(current.a[i].d, project(*pose, current.a[i].p))) < 10)
            current.a[n++] = current.a[i];

    if (n < 30)
        reject("insufficient terrain controls");

    current.n = n;

    return current;
}

static void earth_xyz(const Frame *f, Point pixel, double elevation_m, double out[3]) {
    Point world = project(f->ground, pixel);
    double lat = atan(sinh(world.y / EARTH)), lon = world.x / EARTH;
    double s = sin(lat), c = cos(lat), ecc = .0066943799901413165;
    double normal = EARTH / sqrt(1 - ecc * s * s);

    out[0] = (normal + elevation_m) * c * cos(lon);
    out[1] = (normal + elevation_m) * c * sin(lon);
    out[2] = (normal * (1 - ecc) + elevation_m) * s;
}

static Point perspective(const double camera[11], const double xyz[3]) {
    double x = camera[3], y = camera[7], den = 1;

    for (int i = 0; i < 3; i++) {
        x += camera[i] * xyz[i];
        y += camera[i + 4] * xyz[i];
        den += camera[i + 8] * xyz[i];
    }

    return pt(x / den, y / den);
}

// Integrate a bilinear terrain surface over each camera cell. In one
// dimension the two trapezoids give weights 1/4, 1/2, 1/4. This keeps
// plane slopes and the cell centres fixed when halving the resolution.
Image terrain_cells(Image source) {
    if (source.w < 3 || source.h < 3 || !(source.w % 2) || !(source.h % 2))
        reject("invalid terrain sampling grid");

    Image out = image(source.w / 2, source.h / 2);

    for (int y = 0; y < out.h; y++)
        for (int x = 0; x < out.w; x++) {
            double sum = 0;

            for (int j = 0; j < 3; j++) {
                const float *p = at(source, 2 * x, 2 * y + j);
                sum += (j == 1 ? 2. : 1.) * (p[0] + 2. * p[1] + p[2]);
            }

            *at(out, x, y) = (float)(sum / 16.);
        }

    return out;
}

// A slope steeper than the line of sight hides ground from the camera and
// folds the displacement there. That is real relief, not a camera error.
// Check the camera over level ground instead, at both ends of the terrain.
Grid terrain_field(const Frame *f, Image z, int gap, const double camera[11], const double center[3]) {
    Matrix back = inverse(f->camera.camera);
    Grid field = new_grid(z.w, z.h, f->origin, gap);
    double low = INFINITY, high = -INFINITY;

    for (size_t i = 0; i < count_pixels(z); i++) {
        low = fmin(low, z.p[i]);
        high = fmax(high, z.p[i]);
    }

    for (int pass = 0; pass < 3; pass++) {
        for (int j = 0; j < z.h; j++)
            for (int i = 0; i < z.w; i++) {
                Point p = add(f->origin, pt(i * gap, j * gap));
                double a[3];
                earth_xyz(f, p, pass == 0 ? low : pass == 1 ? high : *at(z, i, j), a);

                for (int k = 0; k < 3; k++)
                    a[k] = (a[k] - center[k]) / 100000;

                Point film = perspective(camera, a);
                Point actual = sub(mul(project(back, mul(add(film, pt(.5, .5)), .25)), 4), pt(.5, .5));
                field.v[j * z.w + i] = sub(actual, p);
            }

        if (pass < 2)
            check_shape(&field, false);
    }

    return field;
}

enum { CELL = 6 };

static Image camera_heights(const Frame *f) {
    enum { HALF = CELL / 2 };

    // Include a half-cell on both sides of the outermost camera nodes.
    Frame view = *f;

    view.origin = sub(f->origin, pt(HALF, HALF));
    view.w = ((f->w + CELL - 1) / CELL + 1) * CELL + HALF;
    view.h = ((f->h + CELL - 1) / CELL + 1) * CELL + HALF;
    Image source = elevation(&view, HALF);
    Image z = terrain_cells(source);

    discard(source.p);

    return z;
}

// Fit a perspective camera to matched ground and film positions. The film
// follows one terrain and the matches possibly a smoother one.
Grid terrain_camera(const Frame *f, Matches pairs, Image heights, Image z) {
    int n = pairs.n;
    double center[3] = {0}, params[11] = {0};
    double *xyz = temporary(area(n, 3), sizeof(double)),
           *design = temporary(area(2 * n, 11), sizeof(double));
    double *rhs = temporary(area(2, n), sizeof(double)), *weight = temporary(area(2, n), sizeof(double));

    for (int i = 0; i < n; i++) {
        Point p = pairs.a[i].p, d = mul(sub(p, f->origin), 1. / CELL);

        earth_xyz(f, p, linear(heights, d.x, d.y), xyz + 3 * i);

        for (int j = 0; j < 3; j++)
            center[j] += xyz[3 * i + j] / n;

        weight[i * 2] = weight[i * 2 + 1] = 1;
    }

    for (int i = 0; i < n; i++) {
        double *row = design + 22 * i;

        rhs[2 * i] = pairs.a[i].d.x;
        rhs[2 * i + 1] = pairs.a[i].d.y;

        for (int j = 0; j < 3; j++) {
            xyz[3 * i + j] = (xyz[3 * i + j] - center[j]) / 100000;
            row[j] = row[15 + j] = xyz[3 * i + j];
            row[8 + j] = -rhs[2 * i] * row[j];
            row[19 + j] = -rhs[2 * i + 1] * row[j];
        }

        row[3] = row[18] = 1;
    }

    int support = 0;
    const double radii[] = {1200, 600, 240, 120, 60, 30};

    for (int pass = 0; pass < 6; pass++) {
        fit_linear(design, rhs, weight, n * 2, 11, 1, params);
        support = 0;

        for (int i = 0; i < n; i++) {
            double error = length(sub(perspective(params, xyz + 3 * i), pairs.a[i].d)) * 10;

            support += error < 60;
            double normalized_distance = error / radii[imin(5, pass + 1)];

            weight[2 * i] = weight[2 * i + 1] = 1. / sqrt(1 + normalized_distance * normalized_distance);
        }
    }

    if (support < 30)
        reject("insufficient terrain agreement");

    return terrain_field(f, z, CELL, params, center);
}

// The overview measures a frame camera on 60 m pixels, and its response to
// height can be off by a tenth. Fit it again to the motion measured in all
// windows. That motion follows the terrain only as far as its smoothing
// allows, so smooth the terrain and its displacement alike.
void refit_camera(Frame *f) {
    const Grid old = f->camera.base;
    Image z = camera_heights(f), soft = image(z.w, z.h), x = image(z.w, z.h), y = image(z.w, z.h);
    const double sigma = 120. / CELL;

    for (size_t i = 0; i < count_pixels(z); i++) {
        x.p[i] = (float)old.v[i].x;
        y.p[i] = (float)old.v[i].y;
    }

    gaussian(z, soft, sigma, 0, false);
    gaussian(x, x, sigma, 0, false);
    gaussian(y, y, sigma, 0, false);
    Matches pairs = {0};

    for (int i = 0; i < f->controls.n; i++) {
        Point p = f->controls.a[i].p, q = add(p, sample_grid(&f->camera.grid, p));
        Point cell = mul(sub(q, f->origin), 1. / CELL);

        q = add(q, pt(linear(x, cell.x, cell.y), linear(y, cell.x, cell.y)));
        q = project(f->camera.camera, mul(add(q, pt(.5, .5)), .25));
        add_match(&pairs, p, sub(mul(q, 4), pt(.5, .5)));
    }

    f->camera.base = terrain_camera(f, pairs, soft, z);
}

void align_overview(Frame *f) {
    int steps[] = {2, 3, 4, 6, 8, 12, 16, 24, 48}, pitch = 48;

    for (int i = 0; i < 9; i++)
        if (imax(f->w, f->h) <= 5000 * steps[i]) {
            pitch = steps[i];
            break;
        }

    Image film = render(f, pitch, false), ref = esri(f, pitch);
    const double *box = f->camera.bounds;
    Matrix pose = orientation(ref, film, pitch, (box[2] - box[0]) / (box[3] - box[1]));
    Matches controls = {0};

    if (fmin(f->scale.x, f->scale.y) <= 10. && f->camera.theta < .001) {
        controls = terrain_ties(ref, film, pitch, &pose);

        for (int i = 0; i < controls.n; i++) {
            Point a = controls.a[i].p, b = controls.a[i].d;

            controls.a[i].p = add(f->origin, sub(mul(add(a, pt(.5, .5)), pitch), pt(.5, .5)));
            controls.a[i].d = add(f->origin, sub(mul(add(b, pt(.5, .5)), pitch), pt(.5, .5)));
        }
    }

    Matrix axis = {{pitch * .25, 0, (f->origin.x + pitch * .5) / 4, 0, pitch * .25,
                    (f->origin.y + pitch * .5) / 4, 0, 0, 1}};

    f->camera.camera = compose(axis, compose(pose, inverse(axis)));
    orient_axes(f, &controls);
    model_bounds(f, film_extent(&f->camera));
    if (controls.n) {
        Image z = camera_heights(f);

        f->camera.base = terrain_camera(f, controls, z, z);
    }

    discard(film.p);
    discard(ref.p);
}
