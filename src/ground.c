#include "vision.h"

// Detail wider than the resampling filter and the grain, narrower than
// cloud shading: compare samples two apart after removing a local mean.
enum { LAG = 2 };

static Image fine_detail(Image photo) {
    Image mass = image(photo.w, photo.h), mean = image(photo.w, photo.h);

    for (size_t i = 0; i < count_pixels(photo); i++)
        mass.p[i] = photo.p[i] > 0 ? 1.f : 0.f;

    gaussian(photo, mean, 4, 0, false);
    gaussian(mass, mass, 4, 0, false);

    // Missing samples stay at zero and take no part in the comparison.
    for (size_t i = 0; i < count_pixels(photo); i++)
        mean.p[i] = photo.p[i] > 0 ? photo.p[i] - mean.p[i] / fmaxf(mass.p[i], .001f) : 0.f;

    discard(mass.p);

    return mean;
}

// Solid cloud and calm water leave film grain and dust, which one sample
// does not share with the next. Even a dark forest or a ploughed field
// shares several times more than half a grey level.
static float block_ground(Image photo, Image detail, int x, int y, int n) {
    double power = 0, shared = 0;
    int count = 0, pairs = 0;

    for (int j = y; j < y + n; j++)
        for (int i = x; i < x + n; i++) {
            if (*at(photo, i, j) <= 0)
                continue;

            double v = *at(detail, i, j);

            power += v * v;
            count++;

            if (i + LAG < photo.w && *at(photo, i + LAG, j) > 0) {
                shared += v * *at(detail, i + LAG, j);
                pairs++;
            }

            if (j + LAG < photo.h && *at(photo, i, j + LAG) > 0) {
                shared += v * *at(detail, i, j + LAG);
                pairs++;
            }
        }

    if (2 * count < n * n || !pairs)
        return -1;

    shared /= pairs;

    return shared > .5 * .5 && shared > .15 * power / count ? 1.f : 0.f;
}

// Average squares of n by n pixels. Those that lack film stay empty.
static Image shrink(Image photo, int n) {
    Image small = image(photo.w / n, photo.h / n);

    for (int y = 0; y < small.h; y++)
        for (int x = 0; x < small.w; x++) {
            float sum = 0;
            bool whole = true;

            for (int j = y * n; j < (y + 1) * n; j++)
                for (int i = x * n; i < (x + 1) * n; i++) {
                    float v = *at(photo, i, j);

                    whole &= v > 0;
                    sum += v;
                }

            *at(small, x, y) = whole ? sum / (float)(n * n) : 0;
        }

    return small;
}

// The elevation model levels every water surface.
static Image level_water(const Frame *f, int w, int h) {
    enum { SAMPLES = 4 };

    Image heights = elevation(f, PATCH / SAMPLES), water = image(w, h);

    for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++) {
            float low = INFINITY, high = -INFINITY;

            for (int y = 0; y <= SAMPLES; y++)
                for (int x = 0; x <= SAMPLES; x++) {
                    float z = *at(heights, i * SAMPLES + x, j * SAMPLES + y);

                    low = fminf(low, z);
                    high = fmaxf(high, z);
                }

            *at(water, i, j) = high - low < .01f ? 1.f : 0.f;
        }

    return water;
}

// On soft film the fine detail drowns in the grain, while roads, fields and
// villages still show in pixels of 40 m. Look for them in the square of
// 960 m around each block. Haze can look the same at that size, so this
// only tells where a comparison is worth a try.
static void look_wider(Image photo, int pitch, Image coarse) {
    int n = imax(1, (int)lrint(4. / pitch));
    Image small = shrink(photo, n), detail = fine_detail(small);

    if (small.w >= PATCH && small.h >= PATCH)
        for (int j = 0; j < coarse.h; j++)
            for (int i = 0; i < coarse.w; i++) {
                double size = (double)PATCH / (pitch * n);
                int x = (int)lrint((i + .5) * size) - PATCH / 2,
                    y = (int)lrint((j + .5) * size) - PATCH / 2;

                x = imax(0, imin(x, small.w - PATCH));
                y = imax(0, imin(y, small.h - PATCH));
                *at(coarse, i, j) = block_ground(small, detail, x, y, PATCH);
            }

    discard(detail.p);
    discard(small.p);
}

// One sample per 240 m block: 1 where the photograph shows ground, 0 where
// cloud, water or blank film hides it and -1 outside the exposure.
// Only the photograph and the reference elevation decide. Whether matching
// worked must never enter here, or a misplaced film could excuse itself.
// Where asked for, coarse is 1 where at least the coarse detail shows.
Image visible_ground(const Frame *f, Image *coarse) {
    int w = f->w / PATCH, h = f->h / PATCH, pitch = 1;
    Image ground = image(w, h);

    if (coarse)
        *coarse = image(w, h);

    void *mark = checkpoint();

    // Grain is only independent at the resolution of the scan.
    while (pitch < PATCH / 4 && (PATCH % pitch || pitch * 10 < fmax(f->scale.x, f->scale.y)))
        pitch++;

    Frame plain = *f;

    plain.shadows = false;
    bool exposed = false;
    Image photo = develop(&plain, pitch, false, &exposed);

    if (exposed) {
        // A kilometre of margin keeps shores visible even if the camera is not
        // yet exactly in place.
        enum { MARGIN = 4 };

        Image detail = fine_detail(photo), level = level_water(f, w, h), water = image(w, h);
        const double *gate = f->camera.bounds;
        int n = PATCH / pitch;

        box_filter(level, water, 2 * MARGIN + 1);
        if (coarse)
            look_wider(photo, pitch, *coarse);

        for (int j = 0; j < h; j++)
            for (int i = 0; i < w; i++) {
                double y = scan_point(&f->camera, xy_at(f, i, j, PATCH)).y;

                float seen = block_ground(photo, detail, i * n, j * n, n);

                // Labels and scratches beyond the gate are not photographs.
                if (y < gate[1] || y > gate[3])
                    seen = -1;

                seen = *at(water, i, j) > .999f ? fminf(seen, 0) : seen;
                *at(ground, i, j) = seen;

                // A wide square on the water sees the shore beside it.
                if (coarse && seen > 0)
                    *at(*coarse, i, j) = 1;
                else if (coarse && (seen < 0 || *at(level, i, j) > .5f))
                    *at(*coarse, i, j) = 0;
            }
    } else
        for (size_t i = 0; i < count_pixels(ground); i++)
            ground.p[i] = -1;

    rewind_work(mark);

    return ground;
}
