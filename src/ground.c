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

// The elevation model levels every water surface. A kilometre of margin
// keeps shores visible even if the camera is not yet exactly in place.
static Image open_water(const Frame *f, int w, int h) {
    enum { SAMPLES = 4, MARGIN = 4 };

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

    box_filter(water, water, 2 * MARGIN + 1);

    return water;
}

// One sample per 240 m block: 1 where the photograph shows ground, 0 where
// cloud, water or blank film hides it and -1 outside the exposure.
// Only the photograph and the reference elevation decide. Whether matching
// worked must never enter here, or a misplaced film could excuse itself.
Image visible_ground(const Frame *f) {
    int w = f->w / PATCH, h = f->h / PATCH, pitch = 1;
    Image ground = image(w, h);
    void *mark = checkpoint();

    // Grain is only independent at the resolution of the scan.
    while (pitch < PATCH / 4 && (PATCH % pitch || pitch * 10 < fmax(f->scale.x, f->scale.y)))
        pitch++;

    Frame plain = *f;

    plain.shadows = false;
    bool exposed = false;
    Image photo = develop(&plain, pitch, false, &exposed);

    if (exposed) {
        Image detail = fine_detail(photo), water = open_water(f, w, h);
        const double *gate = f->camera.bounds;
        int n = PATCH / pitch;

        for (int j = 0; j < h; j++)
            for (int i = 0; i < w; i++) {
                double y = scan_point(&f->camera, xy_at(f, i, j, PATCH)).y;

                float seen = block_ground(photo, detail, i * n, j * n, n);

                // Labels and scratches beyond the gate are not photographs.
                if (y < gate[1] || y > gate[3])
                    seen = -1;

                *at(ground, i, j) = *at(water, i, j) > .999f ? fminf(seen, 0) : seen;
            }
    } else
        for (size_t i = 0; i < count_pixels(ground); i++)
            ground.p[i] = -1;

    rewind_work(mark);

    return ground;
}
