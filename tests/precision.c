#include "road.h"
#include <criterion/criterion.h>
#include <stdlib.h>
#include <string.h>

Test(registration, missing_and_displaced_contours_count_against_agreement) {
    Matches broad = {0}, fine = {0};

    cr_assert_not(consistent_contours(fine, broad));

    for (int i = 0; i < 10; i++) {
        Point p = pt((i % 5) * PATCH, (i / 5) * PATCH);

        add_match(&broad, p, pt(0, 0));
        if (i != 2 && i != 8)
            add_match(&fine, p, pt(i < 6 ? .5 : 1., 0));
    }

    cr_assert(consistent_contours(fine, broad));
    fine.a[0].d.x = .51;
    cr_assert_not(consistent_contours(fine, broad));
    fine.a[0].d.x = .5;
    fine.a[7].d.x = 1.01;
    cr_assert_not(consistent_contours(fine, broad));
    rewind_work(NULL);
}

Test(camera, inverse_projection) {
    Matrix m = {{.98, .23, 510., -.11, 1.4, -343., .00002, .00001, 1}};
    Point p = pt(850, 472);

    cr_assert_lt(length(sub(project(inverse(m), project(m, p)), p)), 1e-8);
    Point a = pt(34.7, 48.3);

    cr_assert_lt(length(sub(lonlat(mercator(a)), a)), 1e-8);
}

Test(reference, parent_tiles_retain_pixel_centres_across_the_four_quadrants) {
    enum { W = 256 };

    unsigned char *src = temporary(W * W, 1), *dst = temporary(W * W, 1);

    for (int y = 0; y < W; y++)
        for (int x = 0; x < W; x++)
            src[y * W + x] = (unsigned char)(x / 2 + y / 2);

    for (int j = 0; j < 2; j++)
        for (int i = 0; i < 2; i++) {
            tile_quadrant(src, 2 + i, 4 + j, dst);

            for (int y = 0; y < W; y += 17)
                for (int x = 0; x < W; x += 17) {
                    double u = clamp((W * i + x + .5) * .5 - .5, 0, W - 1);
                    double v = clamp((W * j + y + .5) * .5 - .5, 0, W - 1);
                    double a = floor(u / 2.) + fmax(0., fmod(u, 2.) - 1.);
                    double b = floor(v / 2.) + fmax(0., fmod(v, 2.) - 1.);
                    cr_assert_eq(dst[y * W + x], (int)floor(a + b + .5));
                }
        }

    rewind_work(NULL);
}

Test(camera, follows_measured_shear_across_a_wide_view) {
    Matrix true_pose = {{1.018, .008, -12, .004, .991, 7, 0, 0, 1}}, estimate_pose = identity();

    enum { N = 96 };

    Match samples[N];
    bool mask[N] = {0};

    for (int i = 0; i < N; i++) {
        Point p = pt((i % 12) * 600, (i / 12) * 880);
        Point measured = project(true_pose, p);

        if (i % 8 == 0)
            measured = add(measured, pt(120, -90));

        samples[i] = (Match){p, measured};
    }

    Matches ties = {.n = N, .a = samples};

    cr_assert_eq(camera_plane(ties, 6, &estimate_pose, mask), N - N / 8);

    for (int i = 0; i < N; i++) {
        Point p = samples[i].p;

        cr_assert_eq(mask[i], i % 8 != 0);
        cr_assert_lt(length(sub(project(estimate_pose, p), project(true_pose, p))), 1e-6);
    }

    rewind_work(NULL);
}

static void distant_patches(void *arg) {
    enum { N = 192 };

    int radius = *(const int *)arg;
    Image a = image(N, N), b = image(N, N);
    unsigned seed = 17;

    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            seed = 1664525U * seed + 1013904223U;
            float v = 1.f + (float)(seed >> 25);
            *at(a, x, y) = v;
            *at(b, (x + 24) % N, (y + N - 21) % N) = v;
        }

    Matches m = patches(a, b, 10, .85, radius);

    for (int i = 0; i < m.n; i++)
        cr_assert_lt(length(sub(sub(m.a[i].d, m.a[i].p), pt(24, -21))), .1);
}

Test(correlation, wide_search_locates_distant_matches_and_rejects_boundary_peaks) {
    int radius = 32;

    cr_assert(attempt(distant_patches, &radius), "%s", failure_reason());
    radius = 24;
    cr_assert_not(attempt(distant_patches, &radius));
}

Test(correlation, assembly_matches_fft) {
    enum { N = 64 };

    float scene[3 * N * N], film[3 * N * N], fast[BINS], reference[BINS];
    unsigned state = 45;

    for (size_t i = 0; i < 3 * N * N; i++) {
        state = 1664525U * state + 1013904223U;
        scene[i] = (float)(state >> 8) / 16777216.f;
    }

    for (int c = 0; c < 3; c++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++)
                film[c * N * N + y * N + x] = scene[c * N * N + ((y + 5) % N) * N + (x - 3 + N) % N];

    const int anchor[] = {22, 22};

    correlate20(fast, film, scene, N, N, anchor, 1);
    correlation_fft(reference, film, scene, N, N, anchor, 1, 20, 10, 3);
    double largest = 0.;

    for (int j = 0; j < BINS; j++)
        largest = fmax(largest, fabs(fast[j] - reference[j]));

    cr_assert_lt(largest, .00001);
    cr_assert_gt(fast[CENTER - 5 * SIDE + 3], .9999);
}

Test(correlation, empty_windows_clear_every_shift) {
    enum { WIDTH = 40 };

    float pattern[3 * WIDTH * WIDTH], zero[3 * WIDTH * WIDTH] = {0}, scores[BINS];
    const int center[] = {10, 10};

    for (int i = 0; i < 3 * WIDTH * WIDTH; i++)
        pattern[i] = (float)(i % 17);

    for (int direction = 0; direction < 2; direction++) {
        for (int i = 0; i < BINS; i++)
            scores[i] = 1;

        correlate20(scores, direction ? pattern : zero, direction ? zero : pattern, WIDTH, WIDTH, center,
                    1);

        for (int i = 0; i < BINS; i++)
            cr_assert_eq(scores[i], 0);
    }
}

Test(correlation, isolated_corners_leave_all_flat_shifts_at_zero) {
    enum { W = 40 };

    const int anchor[] = {10, 10};

    for (int corner = 0; corner < 2; corner++) {
        float photo[3 * W * W] = {0}, target[3 * W * W] = {0}, scores[BINS];
        int plane = corner * 2 * W * W;
        int x = corner ? W - 1 : 0, y = corner ? 29 : 10;
        int peak = corner ? BINS - 1 : 0;

        photo[plane + x * (W + 1)] = 1;
        target[plane + y * (W + 1)] = 1;
        correlate20(scores, photo, target, W, W, anchor, 1);
        cr_assert_float_eq(scores[peak], 1.f, 1e-6f);

        for (int i = 0; i < BINS; i++)
            if (i != peak)
                cr_assert_eq(scores[i], 0.f);
    }
}

Test(accuracy, enforces_both_precision_limits) {
    double good[10] = {1, 2, 3, 4, 5, 5, 8, 10, 10, 20};
    double median[10] = {1, 2, 3, 4, 5.01, 5.01, 8, 9, 9, 9};
    double upper[10] = {1, 2, 3, 4, 4, 4, 4, 10.01, 10.01, 10.01};

    cr_assert(accuracy(good, 10).within);
    cr_assert_not(accuracy(median, 10).within);
    cr_assert_not(accuracy(upper, 10).within);
}

// Sixty-four blocks see the same ground, each with its own noise. Every
// second square of the chess board can claim another place. The votes reach
// 50 m in steps of 5 m, and 100 m in steps of 10 m.
static bool shifted(double east, double other, Point *shift) {
    enum { ACROSS = 8, N = ACROSS * ACROSS };

    Evidence e = {.count = N,
                  .xy = temporary(N, sizeof(Point)),
                  .fine = temporary(N * BINS, sizeof(float)),
                  .score = temporary(N * BINS, sizeof(float))};
    int ids[N];
    unsigned state = 11;

    for (int i = 0; i < N; i++) {
        int x = i % ACROSS, y = i / ACROSS;
        double place = (x / 2 + y / 2) % 2 ? other : east;

        ids[i] = i;
        e.xy[i] = pt(x * PATCH + 11.5, y * PATCH + 11.5);

        for (int j = 0; j < 2 * BINS; j++) {
            double step = j < BINS ? 5 : 10;
            double dx = step * (j % BINS % SIDE - 10) - place, dy = step * (j % BINS / SIDE - 10);
            float *row = j < BINS ? e.fine : e.score;

            state = state * 1664525U + 1013904223U;
            row[i * BINS + j % BINS] =
                (float)(exp(-.003 * (dx * dx + dy * dy)) + .2 * ((state >> 16) / 65536. - .5));
        }
    }

    bool found = area_shift(&e, &(Indices){N, ids}, shift);

    rewind_work(NULL);

    return found;
}

Test(accuracy, an_area_answers_for_its_own_place) {
    Point shift = {0};

    cr_assert_not(shifted(0, 0, &shift));
    cr_assert_not(shifted(4, 4, &shift));
    cr_assert(shifted(10, 10, &shift));
    cr_assert_float_eq(shift.x, 10, 2.6);
    cr_assert_float_eq(shift.y, 0, 2.6);
    cr_assert(shifted(40, 40, &shift));
    cr_assert_float_eq(shift.x, 40, 5.1);
    // Only the votes of 10 m pixels reach this far.
    cr_assert(shifted(80, 80, &shift));
    cr_assert_float_eq(shift.x, 80, 10.1);
}

Test(accuracy, an_area_shift_needs_the_agreement_of_its_blocks) {
    Point shift = {0};

    // Half of the blocks are in place, and the other half oppose the move.
    cr_assert_not(shifted(20, 0, &shift));
    // Two halves that claim different places prove nothing.
    cr_assert_not(shifted(20, -20, &shift));
    // Without any ground the best place is one of chance.
    cr_assert_not(shifted(1000, 1000, &shift));
}

// Every block prefers 10 m a little to 5 m, but half of them see the ground in
// place and the other half deny it. Against the best place within the limit
// the little gain looks clear. It has to beat the present place as well.
Test(accuracy, a_place_has_to_beat_every_place_within_the_limit) {
    enum { ACROSS = 8, N = ACROSS * ACROSS };

    Evidence e = {.count = N,
                  .xy = temporary(N, sizeof(Point)),
                  .fine = temporary(N * BINS, sizeof(float)),
                  .score = temporary(N * BINS, sizeof(float))};
    int ids[N];
    Point shift;

    for (int i = 0; i < N; i++) {
        int x = i % ACROSS, y = i / ACROSS;

        ids[i] = i;
        e.xy[i] = pt(x * PATCH + 11.5, y * PATCH + 11.5);
        e.fine[i * BINS + CENTER + 1] = .01f;
        e.fine[i * BINS + CENTER + 2] = .02f;
        e.fine[i * BINS + CENTER] = x % 2 ? .1f : -.1f;
    }

    cr_assert_not(area_shift(&e, &(Indices){N, ids}, &shift));

    for (int i = 0; i < N; i++)
        e.fine[i * BINS + CENTER] = 0;

    cr_assert(area_shift(&e, &(Indices){N, ids}, &shift));
    cr_assert_float_eq(shift.x, 10, 2.6);
    rewind_work(NULL);
}

// The blocks of an area see the ground in their own noise. Every side of the
// area can claim a place of its own, or none.
static bool matched(const int place[4]) {
    enum { ACROSS = 16, N = ACROSS * ACROSS };

    Evidence e = {
        .count = N, .p = temporary(N, sizeof(Point)), .score = temporary(N * BINS, sizeof(float))};
    Point center = pt(120. * ACROSS, 120. * ACROSS);
    unsigned state = 7;

    for (int i = 0; i < N; i++) {
        int x = i % ACROSS, y = i / ACROSS, there = place[(x >= ACROSS / 2) * 2 + (y >= ACROSS / 2)];

        e.p[i] = pt(240 * x + 120, 240 * y + 120);

        for (int j = 0; j < BINS; j++) {
            state = state * 1664525U + 1013904223U;
            e.score[i * BINS + j] = (float)((state >> 16) / 65536. + (j == there ? .5 : 0));
        }
    }

    bool found = sides_agree(&e, tree_build(e.p, N), center);

    rewind_work(NULL);

    return found;
}

Test(accuracy, an_area_shows_its_ground_by_matches_on_three_sides) {
    int far = CENTER + 7;

    cr_assert(matched((int[]){CENTER, CENTER, CENTER, CENTER}));
    // An area that lies elsewhere shows its ground as well.
    cr_assert(matched((int[]){far, far, far, far}));
    cr_assert(matched((int[]){CENTER, CENTER, CENTER, -1}));
    cr_assert_not(matched((int[]){CENTER, CENTER, -1, -1}));
    cr_assert_not(matched((int[]){CENTER, far, CENTER - 7 * SIDE, CENTER + 7 * SIDE}));
    // Noise alone has a best place too.
    cr_assert_not(matched((int[]){-1, -1, -1, -1}));
}

// All blocks see the ground in place, but one check of one pass finds its
// matches only on some sides of the area.
static bool measured(int sides, int check, int pass) {
    enum { ACROSS = 16, N = ACROSS * ACROSS };

    Evidence e[3];
    Tree *blocks[3];
    Located found[2][3];

    for (int k = 0; k < 3; k++) {
        e[k] = new_evidence(N);
        e[k].count = N;
        memset(e[k].score, 0, N * BINS * sizeof(float));

        for (int i = 0; i < N; i++) {
            int x = i % ACROSS, y = i / ACROSS, side = (x >= ACROSS / 2) * 2 + (y >= ACROSS / 2);

            e[k].xy[i] = pt(x * PATCH + 11.5, y * PATCH + 11.5);
            e[k].p[i] = mul(add(e[k].xy[i], pt(.5, .5)), 10);
            e[k].score[(size_t)i * BINS + CENTER] = .1f;

            for (int j = 0; j < 2; j++) {
                e[k].pass[j].good[i] = k != check || j != pass || side < sides;
                e[k].pass[j].observed[i] = e[k].p[i];
                e[k].pass[j].err[i] = 1;
            }
        }

        blocks[k] = tree_build(e[k].p, N);

        for (int j = 0; j < 2; j++)
            found[j][k] = locate_matches(e + k, j);
    }

    bool enough = measurable(e, blocks, found, pt(120. * ACROSS, 120. * ACROSS));

    rewind_work(NULL);

    return enough;
}

Test(accuracy, an_area_is_measurable_if_every_check_has_its_matches) {
    cr_assert(measured(4, 0, 0));
    cr_assert(measured(3, 1, 1));

    for (int k = 0; k < 6; k++)
        cr_assert_not(measured(2, k % 3, k / 3), "check %d", k);
}

// An area without information is measured on the clear blocks around it.
Test(accuracy, an_empty_area_widens_its_circle) {
    enum { ACROSS = 60 };

    Evidence e = {.count = ACROSS * ACROSS,
                  .p = temporary(ACROSS * ACROSS, sizeof(Point)),
                  .xy = temporary(ACROSS * ACROSS, sizeof(Point)),
                  .score = temporary(ACROSS * ACROSS, BINS * sizeof(float))};
    Point center = pt(120. * ACROSS, 120. * ACROSS);

    for (int i = 0; i < e.count; i++) {
        int x = i % ACROSS, y = i / ACROSS;

        e.xy[i] = pt(x * PATCH + 11.5, y * PATCH + 11.5);
        e.p[i] = mul(add(e.xy[i], pt(.5, .5)), 10);
        // Within 4 km the squares of a chess board disagree by 80 m.
        bool empty = length(sub(e.p[i], center)) < 4000;
        int shift = !empty ? 0 : (x / 2 + y / 2) % 2 ? 4 : -4;

        e.score[(size_t)i * BINS + CENTER + shift] = .1f;
    }

    Tree *blocks = tree_build(e.p, e.count);

    double noise;

    cr_assert_gt(informed_radius(&e, blocks, center, &noise), 2900);
    cr_assert_float_eq(noise, 40, 1e-6);
    cr_assert_float_eq(informed_radius(&e, blocks, pt(2400, 2400), &noise), 2100, 1e-6);
    cr_assert_float_eq(noise, 0, 1e-6);
    rewind_work(NULL);
}

// Ten readings of one road are one road. They cannot condemn a place, and
// next to others they count for no more than half.
Test(accuracy, one_road_alone_gives_no_verdict) {
    int64_t way[24];
    double error[24];
    int ids[24];
    RoadTest test = {.n = 24, .way = way, .error = error};

    for (int i = 0; i < 24; i++) {
        way[i] = i < 14 ? 5 : i < 19 ? 10 : 15;
        error[i] = i < 14 ? 6 : 1;
        ids[i] = i;
    }

    cr_assert_eq(road_accuracy(&test, ids, 14).n, 0);
    cr_assert(road_accuracy(&test, ids, 14).within);
    cr_assert_eq(road_accuracy(&test, ids, 18).n, 0);
    cr_assert_eq(road_accuracy(&test, ids, 24).n, 20);
    cr_assert_float_eq(road_accuracy(&test, ids, 24).median, 3.5, 1e-9);
    rewind_work(NULL);
}

// Twenty roads round a place, half of them across the others, 6 m off. They
// condemn it only if the film shows at least one of them clearly.
Test(accuracy, faint_roads_alone_give_no_verdict) {
    enum { N = 20 };

    int64_t way[N];
    double error[N];
    bool clear[N] = {0};
    Point sensor[N], normal[N], center = {5000, 5000};

    for (int i = 0; i < N; i++) {
        way[i] = i;
        error[i] = 6;
        sensor[i] = pt(5000 + 100 * (i % 5), 5000 + 100 * (i / 5));
        normal[i] = i % 2 ? pt(1, 0) : pt(0, 1);
    }

    RoadTest test = {.n = N,
                     .way = way,
                     .sensor = sensor,
                     .normal = normal,
                     .error = error,
                     .clear = clear,
                     .image_index = tree_build(sensor, N)};
    Accuracy errors;

    cr_assert_not(check_streets(&test, center, &errors));
    cr_assert_eq(errors.n, 0);
    cr_assert(errors.within);
    clear[7] = true;
    cr_assert(check_streets(&test, center, &errors));
    cr_assert_eq(errors.n, N);
    cr_assert_not(errors.within);
    // A road without a reading says nothing, however clear it is.
    error[7] = NAN;
    cr_assert_not(check_streets(&test, center, &errors));
    rewind_work(NULL);
}

// Both pixel sizes add up their scores on the finer grid of shifts.
Test(accuracy, a_peak_keeps_its_place_on_the_finer_grid) {
    float wide[BINS], fine[BINS];
    int best = 0;

    for (int i = 0; i < BINS; i++) {
        double x = i % SIDE - 11.5, y = i / SIDE - 8.;

        wide[i] = (float)exp(-.1 * (x * x + y * y));
    }

    halve_shifts(wide, fine);

    for (int i = 0; i < BINS; i++)
        if (fine[i] > fine[best])
            best = i;

    // 1.5 and -2 pixels of 10 m are 3 and -4 pixels of 5 m.
    cr_assert_eq(best % SIDE - SIDE / 2, 3);
    cr_assert_eq(best / SIDE - SIDE / 2, -4);
    cr_assert_float_eq(fine[best], 1, .01);
}

Test(accuracy, coarse_focus_ignores_verification_blocks) {
    Image target = image(12 * PATCH, 12 * PATCH), film = image(target.w, target.h);
    unsigned state = 6;

    for (size_t i = 0; i < count_pixels(target); i++) {
        state = state * 1664525u + 1013904223u;
        target.p[i] = 20.f + (float)(state >> 24) * .8f;
    }

    gaussian(target, film, 1.2, 0, false);
    Image before, after;
    Image a = optical_resolution(film, target, 2, &before);

    cr_assert_gt(*at(before, 4, 4), 0);

    for (int y = 0; y < film.h; y++)
        for (int x = 0; x < film.w; x++)
            if (reserved(2 * (x / PATCH), 2 * (y / PATCH)))
                *at(film, x, y) = *at(target, x, y);

    Image b = optical_resolution(film, target, 2, &after);

    cr_assert_arr_eq(before.p, after.p, count_pixels(before) * sizeof(float));
    cr_assert_arr_eq(a.p, b.p, count_pixels(a) * sizeof(float));
    rewind_work(NULL);
}

static void shifted_image(void *unused) {
    Image reference = image(1008, 480), film = image(1008, 480);
    unsigned seed = 9;

    for (size_t i = 0; i < count_pixels(reference); i++) {
        seed = 1664525U * seed + 1013904223U;
        reference.p[i] = 40.f + (float)(seed >> 24) * .7f;
    }

    for (int y = 1; y < film.h; y++)
        for (int x = 0; x < film.w - 2; x++)
            *at(film, x + 2, y - 1) = *at(reference, x, y);

    Costs cost = measure(reference, film, 10, false, NULL);
    Matches m = shifts(film, reference, &cost, 4, false, NULL);
    double *errors = temporary((size_t)m.n, sizeof(double));

    for (int i = 0; i < m.n; i++) {
        Match p = m.a[i];

        cr_assert_not(reserved((int)p.p.x / 24, (int)p.p.y / 24));
        errors[i] = length(sub(p.d, pt(2, -1)));
    }

    double q[3];

    quantiles(errors, m.n, q);
    cr_assert_lt(q[2], .15);

    // The same pixel shift at 20 m is twice as large in the camera grid.
    Costs coarse = measure(reference, film, 20, false, NULL);
    Matches rough = shifts(film, reference, &coarse, 4, false, NULL);
    double *scaled = temporary((size_t)rough.n, sizeof(double));

    for (int i = 0; i < rough.n; i++) {
        Match tie = rough.a[i];

        cr_assert_eq(fmod(tie.p.x + .5, 2 * PATCH), PATCH);
        cr_assert_eq(fmod(tie.p.y + .5, 2 * PATCH), PATCH);
        cr_assert_not(reserved((int)tie.p.x / PATCH, (int)tie.p.y / PATCH));
        scaled[i] = length(sub(tie.d, pt(4, -2)));
    }

    quantiles(scaled, rough.n, q);
    cr_assert_lt(q[2], .3);

    // Pixels of half the pitch halve it. Only training patches get scores.
    Costs gathered = gathered_scores(reference, film);
    Matches near = shifts(reduce_image(film, 2), reduce_image(reference, 2), &gathered, 4, false, NULL);
    double *halved = temporary((size_t)near.n, sizeof(double));

    for (int i = 0; i < near.n; i++) {
        cr_assert_not(reserved((int)near.a[i].p.x / PATCH, (int)near.a[i].p.y / PATCH));
        halved[i] = length(sub(near.a[i].d, pt(1, -.5)));
    }

    quantiles(halved, near.n, q);
    cr_assert_lt(q[2], .15);

    DetailScores detail;

    app.threads = 2;
    app.active = 1;
    Costs held = measure(reference, film, 10, true, &detail);

    app.threads = 1;
    Costs a = correlate(reference, film, 10, PRECISE, true, 10);
    Costs b = correlate(film, reference, 10, PRECISE, true, 10);
    Costs narrow = correlate(reference, film, 10, NARROW, true, 10);
    Costs wide = correlate(reference, film, 10, WIDE, true, 10);
    Costs corners = correlate(reference, film, 10, CORNER, true, 10);
    size_t n = area(held.w, held.h);

    for (size_t k = 0; k < n * BINS; k++)
        narrow.values[k] = .25f * (narrow.values[k] + wide.values[k]) + .5f * a.values[k];

    cr_assert_arr_eq(held.values, narrow.values, n * BINS * sizeof(float));

    for (size_t i = 0; i < n; i++)
        for (int j = 0; j < BINS; j++)
            a.values[i * BINS + j] = .5f * (a.values[i * BINS + j] + b.values[i * BINS + BINS - 1 - j]);

    cr_assert_arr_eq(held.origins, a.origins, n * sizeof(Point));
    cr_assert_arr_eq(detail.symmetric, a.values, n * BINS * sizeof(float));
    cr_assert_arr_eq(detail.corners, corners.values, n * BINS * sizeof(float));
}

Test(registration, recovers_signed_translation_on_independent_blocks) {
    cr_assert(attempt(shifted_image, NULL));
}

typedef struct {
    Image map[3], film[3];
} Views;

static void look_closer(void *arg) {
    Views *v = arg;
    Frame f = {.w = 2880, .h = 2304};

    confirm_place(&f, v->map, v->film);
}

static void compare_ground(void *unused) {
    enum { W = 720, H = 576 };

    Views same = {.map[2] = image(W, H), .film[2] = image(W, H)}, other = {.film[2] = image(W, H)};
    unsigned seed = 7;

    for (int i = 0; i < W * H; i++) {
        seed = seed * 1664525U + 1013904223U;
        same.map[2].p[i] = (float)(seed >> 24) - 127.5f;
        seed = seed * 1664525U + 1013904223U;
        other.film[2].p[i] = (float)(seed >> 24) - 127.5f;
    }

    gaussian(same.map[2], same.map[2], 4, 0, false);
    gaussian(other.film[2], other.film[2], 4, 0, false);

    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            *at(same.film[2], x, y) = *at(same.map[2], imax(0, x - 8), imin(H - 1, y + 4));

    for (int i = 0; i < 2; i++) {
        same.map[i] = resize(same.map[2], W / (4 >> i), H / (4 >> i));
        same.film[i] = resize(same.film[2], W / (4 >> i), H / (4 >> i));
        other.film[i] = resize(other.film[2], W / (4 >> i), H / (4 >> i));
    }

    memcpy(other.map, same.map, sizeof other.map);
    cr_assert(survive(look_closer, &same), "%s", failure_reason());
    cr_assert_not(survive(look_closer, &other));
}

Test(registration, only_the_right_ground_foretells_its_landmarks) {
    cr_assert(attempt(compare_ground, NULL), "%s", failure_reason());
}

static void unsafe_mesh(void *unused) {
    Grid g = new_grid(3, 3, pt(0, 0), 12);

    g.v[4] = pt(3, 0);
    check_shape(&g, true);
}

Test(camera, rejects_excessive_stretch) {
    cr_assert_not(attempt(unsafe_mesh, NULL));
}

static void blend_camera(void *unused) {
    Grid g = new_grid(5, 3, pt(0, 0), GAP);

    for (int i = 0; i < g.w * g.h; i++)
        g.v[i] = pt(i % g.w < 2 ? 0 : 3, 1);

    fit_grid(&g, g.v);

    cr_assert_float_eq(g.v[0].x, 0., 1e-9);
    cr_assert_float_eq(g.v[4].x, 3., 1e-9);
    cr_assert_float_eq(g.v[1].x + g.v[2].x, 3., 1e-9);
    cr_assert_lt(g.v[2].x - g.v[1].x, .2 * GAP);

    for (int i = 0; i < g.w * g.h; i++)
        cr_assert_float_eq(g.v[i].y, 1., 1e-9);
}

Test(camera, balances_overlap_without_moving_distant_samples) {
    cr_assert(attempt(blend_camera, NULL));
}

Test(camera, corrects_one_sided_drift_without_moving_flat_or_symmetric_fields) {
    enum { W = 6, H = 8, N = W * H };

    Point points[N];
    Match controls[N];
    Matches m = {.n = N, .a = controls};

    for (int i = 0; i < N; i++) {
        Point p = pt((i % W + 1) * GAP, (i / W - 3.5) * GAP);

        points[i] = p;
        controls[i] = (Match){p, pt(.04 * p.x, 2)};
    }

    Tree *tree = tree_build(points, N);
    Point bias = edge_trend(&m, tree, pt(0, 0), pt(1.4, 2), 52);

    cr_assert_lt(bias.x, 0.);
    cr_assert_lt(fabs(1.4 + bias.x), 1.4);
    cr_assert_float_eq(bias.y, 0., 1e-8);
    Point mid = pt(3.5 * GAP, 0);

    cr_assert_lt(length(edge_trend(&m, tree, mid, pt(.04 * mid.x, 2), 52)), 1e-8);
    // This point is close to the boundary and unevenly supported,
    // but has observations on both sides.
    Point inside = pt(1.25 * GAP, 0);

    cr_assert_eq(length(edge_trend(&m, tree, inside, pt(1.4, 2), 52)), 0.);

    for (int i = 0; i < N; i++)
        controls[i].d = pt(3, 1);

    cr_assert_eq(length(edge_trend(&m, tree, pt(0, 0), pt(3, 1), 52)), 0.);
    rewind_work(NULL);
}

static void parallax_field(void *arg) {
    enum { W = 12, N = W * W };

    const double slope = *(const double *)arg;
    Film film = {.id = "terrain"};
    Frame f = {.w = W * GAP,
               .film = &film,
               .steepest = tan(.607),
               .parallax = 8 * tan(.607) / (W * GAP),
               .camera = {.theta = .607, .span = {W * GAP / 4, W * GAP / 4}}};
    Grid height = new_grid(W, W, pt(0, 0), GAP);
    Point shift[N];
    Match samples[N];
    Matches matches = {.n = N, .a = samples};
    float *scores = temporary(N * BINS, sizeof(float));

    for (int i = 0; i < N; i++) {
        double z = i / W % 2 ? 1. : -1.;

        height.v[i] = pt(z, z * (2. * (i % W) / W - 1.));
        shift[i] = pt(.35, -.25);
        samples[i] = (Match){pt(i % W * GAP, i / W * GAP), pt(.6, .8)};

        for (int j = 0; j < BINS; j++) {
            double x = j % SIDE - 10 - shift[i].x - z * slope;
            double y = j / SIDE - 10 - shift[i].y;

            scores[i * BINS + j] = (float)exp(-.25 * (x * x + y * y));
        }
    }

    fit_parallax(&f, height, matches, scores, shift);

    for (int i = 0; i < N; i++) {
        cr_assert_float_eq(shift[i].x, .35 + height.v[i].x * slope, .06);
        cr_assert_float_eq(shift[i].y, -.25, .06);
    }
}

Test(terrain, corrects_the_applied_field_and_rejects_impossible_slopes) {
    double slope = .4;

    cr_assert(attempt(parallax_field, &slope), "%s", failure_reason());
    slope = 2.5;
    cr_assert_not(attempt(parallax_field, &slope));
    cr_assert_str_eq(failure_reason(), "inconsistent terrain parallax");
}

static void terrain_variation(void *unused) {
    Image heights = image(96, 96);

    for (size_t i = 0; i < count_pixels(heights); i++)
        heights.p[i] = 1400;

    cr_assert_not(uneven_terrain(heights, tan(.6)));

    for (int y = 0; y < heights.h; y++)
        for (int x = 0; x < heights.w; x++)
            *at(heights, x, y) += 100.f * (float)cos(x * M_PI / 8.);

    cr_assert(uneven_terrain(heights, tan(.6)));
    cr_assert_not(uneven_terrain(heights, tan(.1)));
}

Test(camera, relief_depends_on_viewing_angle_and_local_height_changes) {
    cr_assert(attempt(terrain_variation, NULL));
}

Test(correlation, parallel_batches_match_the_serial_output) {
    enum { SIZE = 64, COUNT = 153 };

    float photo[3 * SIZE * SIZE], map[3 * SIZE * SIZE];
    int xy[2 * COUNT];
    float *serial = allocate(COUNT * BINS, sizeof(float)),
          *parallel = allocate(COUNT * BINS, sizeof(float));

    for (int k = 0; k < 3 * SIZE * SIZE; k++) {
        photo[k] = (float)sin(.71 * k);
        map[k] = (float)cos(.83 * k);
    }

    for (int k = 0; k < COUNT; k++) {
        xy[k * 2] = 10 + k % 23;
        xy[k * 2 + 1] = 10 + k / 23;
    }

    app.threads = 4;
    atomic_store(&app.active, 4);
    cr_assert_eq(parallelism(), 1);
    correlate20(serial, photo, map, SIZE, SIZE, xy, COUNT);
    atomic_store(&app.fetching, 3);
    cr_assert_eq(parallelism(), 4);
    correlate20(parallel, photo, map, SIZE, SIZE, xy, COUNT);
    cr_assert_arr_eq(serial, parallel, COUNT * BINS * sizeof(float));
    free(serial);
    free(parallel);
}

Test(camera, finds_the_exposure_beyond_detached_scanner_text) {
    Image im = image(980, 940);
    Rect film = {44, 51, 949, 846};

    for (int y = 0; y < im.h; y++) {
        for (int x = 0; x < im.w; x++) {
            bool photo = x >= film.left && x < film.right && y >= film.top && y < film.bottom;
            bool logo = y > 879 && y < 930 && x < 274 && (x / 11) % 2;

            *at(im, x, y) = photo ? 84.f : logo ? 255.f : 0.f;
        }
    }

    Rect cropped = gate_bounds(im, im.w, im.h, (Rect){0, 0, im.w, im.h});

    cr_assert_leq(cropped.left, film.left);
    cr_assert_leq(cropped.top, film.top);
    cr_assert_geq(cropped.right, film.right);
    cr_assert_geq(cropped.bottom, film.bottom);
    cr_assert_lt(cropped.bottom, 879);
    discard(im.p);
}

Test(camera, work_axes_preserve_every_projected_position) {
    Frame f = {0};

    f.camera.span = pt(1500, 1330);
    f.camera.theta = .0001;
    f.camera.axis = identity();
    f.camera.bounds[2] = 13477;
    f.camera.bounds[3] = 16800;
    f.camera.camera = (Matrix){{.15, -1.1, 1380, .91, .08, 28, .000009, -.00001, 1}};
    frame_axes(&f);
    Camera before = f.camera;
    Matches controls = {0};

    orient_axes(&f, &controls);

    for (int j = 0; j <= 20; j++)
        for (int i = 0; i <= 20; i++) {
            Point p = pt(i * 75., j * 66.5);
            cr_assert_lt(length(sub(negative(&before, p), negative(&f.camera, p))), 1e-7);
        }
}

Test(camera, elevated_black_level_does_not_hide_a_gate) {
    Image a = image(500, 500);

    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w; x++) {
            float base = (float)(25 + 5 * sin(.13 * x + .019 * y));
            *at(a, x, y) = x < 36 || x >= 475 || y < 40 || y >= 449 ? base : base + 100;
        }

    Rect box = gate_bounds(a, a.w, a.h, (Rect){0, 0, a.w, a.h});

    cr_assert(box.left > 20 && box.left <= 36);
    cr_assert(box.right >= 475 && box.right < 490);
    cr_assert(box.top <= 40 && box.top > 26);
    cr_assert(box.bottom >= 449 && box.bottom < 465);
    discard(a.p);
}

Test(camera, only_disjoint_camera_windows_share_a_guided_fit) {
    Frame frames[4] = {{.origin = {-1600, 0}, .w = 1200, .h = 900},
                       {.origin = {300, 0}, .w = 1000, .h = 900},
                       {.origin = {-500, 900}, .w = 1400, .h = 600},
                       {.origin = {-700, 400}, .w = 1200, .h = 600}};

    cr_assert_eq(disjoint_windows(frames, 4), 3);
    frames[2].origin.y--;
    cr_assert_eq(disjoint_windows(frames, 4), 2);
    frames[1].origin.x = -401;
    cr_assert_eq(disjoint_windows(frames, 4), 1);
    cr_assert_eq(disjoint_windows(frames, 1), 1);
}

Test(camera, border_windows_keep_all_pixels_and_the_sampling_lattice) {
    const int sizes[] = {7008, 7200, 7224, 9792, 9816, 10968, 12336, 24144, 26160, 55896, 60000};

    for (size_t j = 0; j < sizeof sizes / sizeof sizes[0]; j++) {
        int size = sizes[j], n, pos = 0;
        FitSpan *spans = fit_axis(size, size, false, &n);

        for (int i = 0; i < n; i++) {
            FitSpan s = spans[i];

            cr_assert_eq(s.start % 144, 0);
            cr_assert_eq(s.first % 144, 0);
            cr_assert_eq(s.first, pos);
            cr_assert_gt(s.past, pos);
            cr_assert_geq(s.start, 0);
            cr_assert_leq(s.end, size);
            cr_assert_leq(s.start, imax(0, pos - 1152));
            cr_assert_geq(s.end, imin(size, s.past + 1152));
            cr_assert_leq(s.end - s.start, 7200);
            pos = s.past;
        }

        cr_assert_eq(pos, size);
        discard(spans);
    }
}

Test(camera, redistributes_overlap_without_moving_the_edge_windows) {
    int n;
    FitSpan *spans = fit_axis(60000, 58080, false, &n);

    cr_assert_eq(n, 12);
    cr_assert_eq(spans[0].end, 4752 + 2304);
    cr_assert_eq(spans[n - 1].start, 52992);

    for (int i = 1; i < n; i++) {
        cr_assert_eq(spans[i - 1].end - spans[i].start, 2304);
        cr_assert_gt(spans[i].offset, spans[i - 1].offset);
    }

    discard(spans);
    spans = fit_axis(58080, 60000, false, &n);
    cr_assert_eq(n, 12);

    for (int i = 1; i < n; i++)
        cr_assert_eq(spans[i - 1].end - spans[i].start, 2304);

    discard(spans);
    spans = fit_axis(10944, 2808, true, &n);
    cr_assert_eq(n, 1);
    cr_assert_eq(spans[0].end, 10944);
    discard(spans);
}

Test(camera, keeps_the_original_apertures_if_the_count_cannot_drop) {
    int n;
    FitSpan *spans = fit_axis(24144, 2808, false, &n);

    cr_assert_eq(n, 5);

    for (int i = 0; i < n; i++) {
        int pos = i * 4896;

        cr_assert_eq(spans[i].first, pos);
        cr_assert_eq(spans[i].past, imin(24144, pos + 4896));
        cr_assert_eq(spans[i].start, imin(16992, imax(0, pos - 1152)));
        cr_assert_eq(spans[i].end, imin(24144, spans[i].start + 7200));
    }

    discard(spans);
}

Test(coverage, distinguishes_point_locations_from_area_boundaries) {
    Camera camera = {.axis = identity(),
                     .camera = identity(),
                     .span = {100, 100},
                     .theta = .0001,
                     .bounds = {0, 0, 100, 100}};
    GEOSContextHandle_t g = GEOS_init_r();
    GEOSGeometry *frame = GEOSGeom_createRectangle_r(g, 10, 10, 80, 80);
    GEOSGeometry *inside = GEOSGeom_createPointFromXY_r(g, 50, 50);
    GEOSGeometry *outside = GEOSGeom_createPointFromXY_r(g, 5, 50);
    GEOSGeometry *empty = GEOSGeom_createEmptyPoint_r(g);
    GEOSGeometry *town = GEOSGeom_createRectangle_r(g, 60, 25, 100, 55);
    Point middle;

    cr_assert_eq(place_overlap(g, inside, frame, &camera, &middle), 1.);
    cr_assert_eq(place_overlap(g, outside, frame, &camera, &middle), 0.);
    cr_assert_lt(place_overlap(g, empty, frame, &camera, &middle), 0.);
    cr_assert_float_eq(place_overlap(g, town, frame, &camera, &middle), .5, .000001);
    // The middle of the part on the photograph, not of the whole town.
    cr_assert_float_eq(middle.x, 70, .01);
    cr_assert_float_eq(middle.y, 40, .01);
    GEOSGeom_destroy_r(g, town);
    GEOSGeom_destroy_r(g, empty);
    GEOSGeom_destroy_r(g, inside);
    GEOSGeom_destroy_r(g, outside);
    GEOSGeom_destroy_r(g, frame);
    GEOS_finish_r(g);
}

static void reject_after_fit(void *unused) {
    int *parent = temporary(1, sizeof(int));

    *parent = 3;
    void *mark = checkpoint();

    temporary(15, sizeof(double));
    int *controls = temporary(1, sizeof(int));

    *controls = 9;
    temporary(10, sizeof(Point));
    rewind_keeping(mark, controls);
    cr_assert_eq(*parent, 3);
    cr_assert_eq(*controls, 9);
    reject("later check failed");
}

Test(registration, retained_controls_belong_to_the_current_attempt) {
    cr_assert_not(attempt(reject_after_fit, NULL));
    cr_assert_str_eq(failure_reason(), "later check failed");
    cr_assert_null(checkpoint());
}

Test(registration, recognizes_missing_patch_support_before_fitting) {
    Image map = image(384, 384);

    for (size_t i = 0; i < count_pixels(map); i++)
        map.p[i] = 84.f;

    cr_assert_not(needs_finer_reference(map));
    // An isolated dark patch still has plenty of nearby detail.
    *at(map, 32, 32) = 0.f;
    cr_assert_not(needs_finer_reference(map));

    for (int j = 0; j < 5; j++)
        for (int i = 0; i < 5; i++)
            *at(map, 18 + i * 48, 18 + j * 48) = 1.f;

    cr_assert(needs_finer_reference(map));
    cr_assert_eq(*at(map, 18, 18), 1.f);
    discard(map.p);
}

Test(terrain, requires_neighbouring_patches_before_moving_a_slope) {
    enum { DIM = 9 };

    Grid grid = new_grid(DIM, DIM, pt(0, 0), GAP);
    Match samples[DIM * DIM] = {0};
    Matches ties = {.n = DIM * DIM, .a = samples};

    for (int y = 0; y < DIM; y++)
        for (int x = 0; x < DIM; x++)
            samples[y * DIM + x].p = pt(x * GAP, y * GAP);

    int center = DIM * DIM / 2;

    ties.a[center].d = pt(-12, 8);
    terrain_motion(&grid, ties, 2);

    for (int i = 0; i < ties.n; i++)
        cr_assert_eq(len2(grid.v[i]), 0.);

    for (int i = 0; i < ties.n; i++)
        if (i != center)
            ties.a[i].d = pt(4, 0);

    terrain_motion(&grid, ties, 2);
    cr_assert_float_eq(grid.v[center].x, 6.4, .02);
    cr_assert_float_eq(grid.v[center].y, 0., .02);
    rewind_work(NULL);
}

Test(terrain, a_moved_slope_leaves_the_empty_ground_beside_it_in_place) {
    enum { DIM = 8, LONG = 28 };

    Grid grid = new_grid(LONG, DIM, pt(0, 0), GAP);
    Match samples[DIM * DIM];
    Matches ties = {.n = DIM * DIM, .a = samples};

    for (int i = 0; i < ties.n; i++) {
        samples[i].p = pt((i % DIM) * GAP, (i / DIM) * GAP);
        samples[i].d = pt(4, 0);
    }

    terrain_motion(&grid, ties, 2);
    cr_assert_float_eq(grid.v[DIM / 2 * LONG + DIM / 2].x, 6.4, .02);
    cr_assert_float_eq(grid.v[DIM / 2 * LONG + LONG - 1].x, 0., .5);
    rewind_work(NULL);
}

static void sweep_tilt(double gradient, bool dim) {
    Frame f = {.origin = {12000, 240}, .w = 4000, .h = 2400, .extent = {0, 0, 28000, 2880}};

    f.shadows = dim;
    f.rugged = dim;
    Camera *cam = &f.camera;

    cam->span = pt(7000, 720);
    cam->camera = identity();
    cam->grid = new_grid(f.w / GAP + 2, f.h / GAP + 2, f.origin, GAP);
    Grid g = cam->grid;
    Point *observed = temporary(area(g.w, g.h), sizeof(Point));

    for (int y = 0; y < g.h; y++)
        for (int x = 0; x < g.w; x++) {
            Point p = xy_at(&f, x * GAP, y * GAP, 1);
            double u = (p.x + .5) / 4 - 3500, v = (p.y + .5) / 4 - 360;
            double scale = 1. / (1 - gradient * v);
            Point sample_point = pt(3500 + (u + .02 * v) * scale, 360 + v * scale);
            observed[y * g.w + x] = sub(mul(sample_point, 4), add(f.origin, pt(.5, .5)));
        }

    calibrate_sweep(&f, observed);

    for (int y = 0; y < g.h; y++)
        for (int x = 0; x < g.w; x++) {
            cr_assert_lt(length(sub(observed[y * g.w + x], pt(x * GAP, y * GAP))), 1e-6);
        }

    for (int i = 0; i < 2; i++) {
        double x = i * 7000.;
        Point top = project(cam->camera, pt(x, 0)), bottom = project(cam->camera, pt(x, 720));

        cr_assert_float_eq((bottom.x - top.x) / (bottom.y - top.y), .02 + gradient * (x - 3500), 1e-9);
    }

    rewind_work(NULL);
}

Test(camera, long_sweep_models_opposite_edge_tilts_without_moving_controls) {
    sweep_tilt(.00007, false);
    sweep_tilt(-.000025, true);
}

// A camera 170 km up that looks to one side while it sweeps and flies on.
static Camera side_view(double side) {
    Camera c = {.theta = .5, .span = {5000, 600}, .bounds = {0, 0, 200000, 20000}, .row = -.3};
    double altitude = 4250, middle = 2500, tall = .1 / (c.span.y * cos(.7 * c.theta)),
           half = tan(c.theta);
    Matrix place = {{1 / altitude, 0, -middle / altitude + tan(side), 0, 1 / altitude,
                     -c.span.y / 2 / altitude, 0, 0, 1}};
    Matrix turn = {{cos(side), 0, -sin(side), 0, 1, 0, sin(side), 0, cos(side)}};
    Matrix rays = {{2 * half / c.span.x, 0, -half, 0, tall, -tall * c.span.y / 2, 0, 0, 1}};

    c.camera = compose(inverse(rays), compose(turn, place));
    c.nadir = pt(middle - altitude * tan(side), c.span.y / 2);
    c.curve = 40 / (2 * EARTH * altitude);
    c.drift = pt(-20, 150);

    return c;
}

Test(camera, a_long_sweep_sees_every_point_where_it_looks) {
    for (int turned = 0; turned < 2; turned++) {
        Camera c = side_view(.4);

        c.flip = turned;

        for (int x = 0; x <= 200000; x += 40000)
            for (int y = 0; y <= 20000; y += 5000) {
                Point film = pt(x, y), map = out_of_view(&c, film_view(&c, film));
                Point back = scan_point(&c, sub(mul(map, 4), pt(.5, .5)));

                cr_assert_lt(length(sub(back, film)), .5);
            }
    }
}

Test(camera, finds_the_direction_and_the_flight_of_a_side_view) {
    enum { COLUMNS = 21, ROWS = 7 };

    Frame f = {.aimed = true, .panorama = true, .camera = side_view(.4)};
    Camera *c = &f.camera, truth = *c;
    Match points[COLUMNS * ROWS];

    for (int i = 0; i < COLUMNS * ROWS; i++) {
        Point film = pt(i % COLUMNS * 10000, i / COLUMNS * 20000. / (ROWS - 1));

        points[i] = (Match){out_of_view(c, film_view(c, film)), film};
    }

    // One wrong landmark must not turn the camera.
    points[40].p.x += 60;
    locate_nadir(&f);
    cr_assert_float_eq(1 / f.parallax, 4250, 1);
    cr_assert_float_eq(f.steepest, tan(.9), .001);
    cr_assert_lt(length(sub(c->nadir, truth.nadir)), 1);
    *c = side_view(.35);
    c->drift = pt(0, 0);
    c->row = 0;
    locate_nadir(&f);
    double trust[COLUMNS * ROWS];

    for (int i = 0; i < COLUMNS * ROWS; i++)
        trust[i] = 1;

    fit_view(&f, points, trust, COLUMNS * ROWS, 0);
    cr_assert_float_eq(1 / f.parallax, 4250, 10);
    cr_assert_lt(length(sub(c->nadir, truth.nadir)), 20);
    cr_assert_lt(length(sub(c->drift, truth.drift)), 10);
    cr_assert_float_eq(c->row, truth.row, .02);

    for (int i = 0; i < COLUMNS * ROWS; i++)
        if (i != 40)
            cr_assert_lt(length(sub(out_of_view(c, film_view(c, points[i].d)), points[i].p)), .25);

    rewind_work(NULL);
}

Test(camera, landmarks_on_a_part_of_the_strip_do_not_turn_the_camera) {
    enum { COLUMNS = 20, ROWS = 7, WRONG = 5, N = COLUMNS * ROWS };

    Match points[N];
    double trust[N];
    Camera truth = side_view(.4);
    unsigned state = 5;

    for (int i = 0; i < N; i++) {
        Point film = pt(i % COLUMNS * 1000, i / COLUMNS * 20000. / (ROWS - 1)), error;

        state = 1664525U * state + 1013904223U;
        error.x = (state >> 24) / 128. - 1;
        state = 1664525U * state + 1013904223U;
        error.y = (state >> 24) / 128. - 1;
        points[i] = (Match){add(out_of_view(&truth, film_view(&truth, film)), error), film};
        trust[i] = 1;
    }

    // A few false ones at the other end have no support.
    for (int i = 0; i < WRONG; i++) {
        points[i].d.x += 150000;
        trust[i] = 0;
    }

    for (int held = 0; held < 2; held++) {
        Frame f = {.aimed = true, .panorama = true, .held = held, .camera = side_view(.39)};
        Camera *c = &f.camera;

        c->drift = pt(0, 0);
        c->row = 0;
        f.tilt = locate_nadir(&f);
        fit_view(&f, points, trust, N, .9);
        Point first = locate_nadir(&f);

        cr_assert(f.held);
        cr_assert_lt(length(c->drift), 150);
        cr_assert_lt(fabs(c->row), .5);
        // Without a footprint the next fit starts from the first.
        if (held)
            cr_assert_lt(fabs(atan(first.x) - atan(f.tilt.x)), .02);
        else
            cr_assert_lt(length(sub(f.tilt, first)), 1e-9);
    }

    rewind_work(NULL);
}

Test(camera, the_curve_of_a_strip_ends_where_its_landmarks_end) {
    enum { DENSE = 400, SPARSE = 10 };

    Matches ties = {0};

    // Many landmarks on the first half of the strip, few on the second.
    for (int i = 0; i < DENSE; i++)
        add_match(&ties, pt(i * 10, 0), pt(0, 0));

    for (int i = 0; i < SPARSE; i++)
        add_match(&ties, pt(4000 + i * 400, 0), pt(0, 0));

    cr_assert_eq(curve_support(ties, .001, 2000, 500), 1);
    double border = curve_support(ties, .001, 4300, 500), last = curve_support(ties, .001, 4450, 500);

    cr_assert(border < 1 && last < border && last > 0);
    cr_assert_eq(curve_support(ties, .001, 7000, 500), 0);
    rewind_work(NULL);
}

Test(camera, fits_measured_aperture_on_the_same_lattice) {
    Sheet sheet = {.clip = {0, 0, 1000, 400}, .transform = identity()};
    Frame f = {.origin = {-144, -144},
               .w = 1296,
               .h = 720,
               .camera = {.sheet = &sheet,
                          .n = 1,
                          .theta = .27,
                          .span = {250, 100},
                          .bounds = {0, 0, 1000, 400},
                          .camera = identity()}};
    Grid g = new_grid(f.w / GAP + 2, f.h / GAP + 2, f.origin, GAP);

    f.camera.grid = g;
    Point centered = aperture_origin(&f);

    cr_assert_eq(centered.x, f.origin.x);
    cr_assert_eq(centered.y, f.origin.y);

    for (int i = 0; i < g.w * g.h; i++)
        g.v[i] = pt(330, -240);

    Point moved = aperture_origin(&f);

    cr_assert_eq(moved.x, -432);
    cr_assert_eq(moved.y, 144);
    cr_assert_eq(f.origin.x, -144);
    cr_assert_eq(f.origin.y, -144);
    discard(g.v);
}

Test(correlation, narrow_fft_reproduces_every_used_shift) {
    enum { W = 96, M = 41 };

    float *a = temporary(3 * W * W, sizeof(float)), *b = temporary(3 * W * W, sizeof(float));
    unsigned state = 3;

    for (int i = 0; i < 3 * W * W; i++) {
        state = 1664525U * state + 1013904223U;
        a[i] = (float)(state >> 8) / 16777216.f;
    }

    for (int i = 0; i < 3 * W * W; i++)
        b[i] = a[(i + 5 * W - 7) % (3 * W * W)];

    float wide[M * M], compact[BINS];
    const int center[] = {26, 26};

    correlation_fft(wide, a, b, W, W, center, 1, 44, M / 2, 3);
    correlation_fft(compact, a, b, W, W, center, 1, 44, SIDE / 2, 3);

    for (int i = 0; i < SIDE; i++)
        for (int j = 0; j < SIDE; j++)
            cr_assert_float_eq(compact[i * SIDE + j], wide[(i + 10) * M + j + 10], 1e-5);

    cr_assert_gt(compact[CENTER + 5 * SIDE - 7], .9999f);
    rewind_work(NULL);
}

Test(terrain, camera_cells_integrate_elevation_without_moving_slopes) {
    Image in = image(17, 13);

    for (int y = 0; y < in.h; y++)
        for (int x = 0; x < in.w; x++)
            *at(in, x, y) = (float)(30 + 2 * x - 4 * y);

    Image out = terrain_cells(in);

    cr_assert_eq(out.w, 8);
    cr_assert_eq(out.h, 6);

    for (int y = 0; y < out.h; y++)
        for (int x = 0; x < out.w; x++)
            cr_assert_eq(*at(out, x, y), *at(in, 2 * x + 1, 2 * y + 1));

    *at(in, 7, 7) += 120.f;
    Image peak = terrain_cells(in);

    cr_assert_eq(*at(peak, 3, 3) - *at(out, 3, 3), 30.f);
    cr_assert_eq(*at(peak, 2, 3), *at(out, 2, 3));
    rewind_work(NULL);
}

// A distant camera moves every point of a ridge by three quarters of its
// height, so the far side of the ridge folds. A stretch breaks the camera.
static void hidden_slope(void *arg) {
    enum { N = 41, GRID = 6, MID = N / 2 };

    const double lat = .85, lon = .5, y = EARTH * asinh(tan(lat)), k = 10 * cosh(y / EARTH);
    const double ecc = .0066943799901413165, normal = EARTH / sqrt(1 - ecc * sin(lat) * sin(lat));
    const double east[] = {-sin(lon), cos(lon), 0};
    const double north[] = {-sin(lat) * cos(lon), -sin(lat) * sin(lon), cos(lat)};
    const double up[] = {cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)};
    double stretch = *(const double *)arg, camera[11] = {0}, center[3];
    Frame f = {.origin = pt(-MID * GRID, -MID * GRID),
               .ground = {{k, 0, lon * EARTH, 0, -k, y, 0, 0, 1}}};

    f.camera.camera = identity();

    for (int i = 0; i < 3; i++) {
        center[i] = normal * (i == 2 ? 1 - ecc : 1) * up[i];
        camera[i] = 10000 * (stretch * east[i] - .75 * up[i]);
        camera[i + 4] = -10000 * north[i];
    }

    Image heights = image(N, N);

    for (int j = 0; j < N; j++)
        for (int i = 0; i < N; i++)
            *at(heights, i, j) = (float)fmax(0, 240 - 120 * abs(i - MID));

    Grid field = terrain_field(&f, heights, GRID, camera, center);
    const Point *row = field.v + MID * N;

    cr_assert_float_eq(row[MID].x, -18, .1);
    cr_assert_float_eq(row[MID + 1].x, -9, .1);
    cr_assert_float_eq(row[MID + 2].x, 0, .1);
    cr_assert_float_eq(row[MID + 3].x, 0, .1);
}

Test(terrain, hidden_slopes_do_not_condemn_a_camera_that_is_regular_over_level_ground) {
    double stretch = 1;

    cr_assert(attempt(hidden_slope, &stretch), "%s", failure_reason());

    const double broken[] = {-1, 0, .4, 1.8};

    for (int i = 0; i < 4; i++) {
        stretch = broken[i];
        cr_assert_not(attempt(hidden_slope, &stretch));
        cr_assert_str_eq(failure_reason(), "fold or excessive change of scale");
    }
}

static void camera_from_matches(void *unused) {
    enum { N = 81, GRID = 6, MID = N / 2 * GRID };

    const double lat = .85, lon = .5, y = EARTH * asinh(tan(lat)), k = 10 * cosh(y / EARTH);
    const double ecc = .0066943799901413165, normal = EARTH / sqrt(1 - ecc * sin(lat) * sin(lat));
    const double east[] = {-sin(lon), cos(lon), 0};
    const double north[] = {-sin(lat) * cos(lon), -sin(lat) * sin(lon), cos(lat)};
    const double up[] = {cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)};
    double camera[11] = {[3] = MID, [7] = MID}, center[3];
    Frame f = {.ground = {{k, 0, lon * EARTH - k * MID, 0, -k, y + k * MID, 0, 0, 1}}};

    f.camera.camera = identity();

    for (int i = 0; i < 3; i++) {
        center[i] = normal * (i == 2 ? 1 - ecc : 1) * up[i];
        camera[i] = 10000 * (east[i] - .6 * up[i]);
        camera[i + 4] = -10000 * (north[i] + .2 * up[i]);
    }

    Image heights = image(N, N);

    for (int j = 0; j < N; j++)
        for (int i = 0; i < N; i++)
            *at(heights, i, j) = (float)(300 + 200 * sin(i * .21) * cos(j * .17));

    Grid truth = terrain_field(&f, heights, GRID, camera, center);
    Matches pairs = {0};

    // Every tenth match is wrong by 2.5 km.
    for (int i = 0; i < N * N; i += 3) {
        Point p = pt(i % N * GRID, i / N * GRID);

        add_match(&pairs, p, add(add(p, truth.v[i]), i % 30 ? pt(0, 0) : pt(200, -150)));
    }

    Grid field = terrain_camera(&f, pairs, heights, heights);

    for (int i = 0; i < N * N; i++)
        cr_assert_lt(length(sub(field.v[i], truth.v[i])), .1);
}

Test(terrain, matches_recover_the_response_of_a_camera_to_height) {
    cr_assert(attempt(camera_from_matches, NULL), "%s", failure_reason());
}

Test(terrain, assigns_boundary_points_to_the_correct_copernicus_tile) {
    Point a = terrain_tile(pt(31. - .25 / 3600, 47. + .25 / 3600));
    Point b = terrain_tile(pt(31. - .75 / 3600, 47. + .75 / 3600));
    Point c = terrain_tile(pt(31. - .45 / 2400, 52.5));

    cr_assert_eq(a.x, 31);
    cr_assert_eq(a.y, 46);
    cr_assert_eq(b.x, 30);
    cr_assert_eq(b.y, 47);
    cr_assert_eq(c.x, 31);
}

Test(image, streaming_filters_preserve_in_place_results_at_edges) {
    // Small images need reflected rows more than once. Larger ones wrap
    // the working rows before the complete image has been read.
    for (int h = 1; h <= 41; h += 4) {
        int w = (h % 8 == 1) ? 29 : 141;
        Image original = image(w, h), out = image(w, h), copy = image(w, h);
        size_t n = count_pixels(original);

        for (size_t i = 0; i < n; i++)
            original.p[i] = (float)((i * i + 17 * i) % 251);

        for (int mode = 0; mode < 3; mode++) {
            memcpy(copy.p, original.p, n * sizeof(float));
            if (mode == 0) {
                box_filter(original, out, 13);
                box_filter(copy, copy, 13);
            } else {
                gaussian(original, out, 1.6, 0, mode == 2);
                gaussian(copy, copy, 1.6, 0, mode == 2);
            }

            cr_assert_arr_eq(out.p, copy.p, n * sizeof(float));
        }

        rewind_work(NULL);
    }
}

Test(image, resizing_preserves_pixel_areas_and_sample_centres) {
    Image src = image(5, 3);

    for (int i = 0; i < 15; i++)
        src.p[i] = (float)i;

    Image small = resize(src, 2, 2);

    // Both output rows include half the middle input row. The centre
    // column is shared in the same way by the two output columns.
    for (int j = 0; j < 2; j++)
        for (int i = 0; i < 2; i++) {
            double horizontal = i ? 3.2 : .8, vertical = j ? 25. / 3 : 5. / 3;
            cr_assert_float_eq(*at(small, i, j), horizontal + vertical, 2e-6);
        }

    Image large = resize(src, 13, 7);

    for (int j = 0; j < large.h; j++)
        for (int i = 0; i < large.w; i++)
            cr_assert_eq(*at(large, i, j),
                         linear(src, (i + .5) * (5. / 13) - .5, (j + .5) * (3. / 7) - .5));

    rewind_work(NULL);
}

Test(registration, every_texture_scale_excludes_reserved_pixels) {
    Image a = image(241, 195), b = image(a.w, a.h);

    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w; x++) {
            float v = (float)((x * y + 17 * x + 13 * y) % 251);
            *at(a, x, y) = v;
            *at(b, x, y) = reserved(x / PATCH, y / PATCH) ? 255.f - v : v;
        }

    for (int octave = 0; octave < 2; octave++) {
        Texture first = filter_texture(a, PATCH, octave != 0),
                second = filter_texture(b, PATCH, octave != 0);

        for (int step = 16; step >= 2; step /= 2) {
            Image u = texture_band(first, step), v = texture_band(second, step);

            cr_assert_arr_eq(u.p, v.p, count_pixels(u) * sizeof(float));
        }
    }

    rewind_work(NULL);
}

Test(image, strided_blur_uses_only_the_selected_tile) {
    Image source = image(181, 83), tile = image(145, 61);
    Image copy = image(tile.w, tile.h), direct = image(tile.w, tile.h);

    for (int y = 0; y < tile.h; y++) {
        for (int x = 0; x < tile.w; x++)
            *at(tile, x, y) = (float)((x * x + 19 * y + 11 * x * y) % 251) + 5.f;

        memcpy(at(source, 13, y + 9), at(tile, 0, y), (size_t)tile.w * sizeof(float));
    }

    for (int zero = 0; zero <= 1; zero++) {
        for (int size = 0; size < 4; size++) {
            gaussian(tile, copy, 1.3, size, zero);
            gaussian_rows(at(source, 13, 9), source.w, direct, 1.3, size, zero);
            cr_assert_arr_eq(direct.p, copy.p, count_pixels(tile) * sizeof(float));
        }
    }

    rewind_work(NULL);
}

Test(registration, signed_peak_matches_the_full_score_surface) {
    float raw[BINS], transformed[BINS];
    const int peaks[] = {0, CENTER, SIDE + 1, BINS - 1};

    for (int test = 0; test < 4; test++) {
        for (int j = 0; j < BINS; j++) {
            int x = (j % SIDE) - (peaks[test] % SIDE);
            int y = (j / SIDE) - (peaks[test] / SIDE);

            raw[j] = 1.f / (float)(1 + x * x + y * y) + .003f * (float)((j * 5) % 19) - .19f;
        }

        if (test == 2)
            raw[CENTER] = raw[peaks[test]];

        for (int j = 0; j < BINS; j++)
            transformed[j] = copysignf(cbrtf(raw[j] * raw[j]), raw[j]);

        Shift full = locate_peak(transformed, .5, 25, false);
        Shift quick = locate_peak(raw, .5, 25, true);

        cr_assert_eq(full.ok, quick.ok);
        cr_assert_eq(full.peak, quick.peak);
        cr_assert_eq(full.separation, quick.separation);
        cr_assert_eq(full.d.x, quick.d.x);
        cr_assert_eq(full.d.y, quick.d.y);
    }
}

static void sparse_controls(void *arg) {
    // The larger kernel reaches beyond the image. There are exactly
    // 32 usable blocks plus 16 reserved blocks in this footprint.
    enum { W = 6, H = 8, N = W * H };

    bool conflict = *(const bool *)arg;
    Image film = image(W * PATCH, H * PATCH);
    Costs c = {.w = W,
               .h = H,
               .spacing = 1,
               .origins = temporary(N, sizeof(Point)),
               .values = temporary(N * BINS, sizeof(float))};

    for (int k = 0; k < N; k++) {
        int x = k % W, y = k / W;

        c.origins[k] = pt(x * PATCH, y * PATCH);
        int dx = reserved(x, y) || (conflict && (x + y) % 2) ? -3 : 3;

        c.values[k * BINS + CENTER + dx] = 1.f;
    }

    Matches m = shifts(film, film, &c, 10., false, NULL);

    cr_assert_geq(m.n, 30);

    for (int k = 0; k < m.n; k++) {
        Point p = m.a[k].p;

        cr_assert_not(reserved((int)p.x / PATCH, (int)p.y / PATCH));
        cr_assert_float_eq(m.a[k].d.x, 3., 1e-6);
    }
}

Test(registration, confirms_sparse_landmarks_only_when_both_groups_agree) {
    bool conflict = false;

    cr_assert(attempt(sparse_controls, &conflict), "%s", failure_reason());
    conflict = true;
    cr_assert_not(attempt(sparse_controls, &conflict));
}

Test(registration, sparse_consensus_retains_existing_controls_and_rejects_unrelated_peaks) {
    enum { W = 36, N = W * W };

    Costs c = {.w = W,
               .h = W,
               .spacing = 1,
               .origins = temporary(N, sizeof(Point)),
               .values = temporary(N * BINS, sizeof(float))};
    Shift *chosen = temporary(N, sizeof(Shift));

    for (int i = 0; i < N; i++) {
        int x = i % W, y = i / W;

        c.origins[i] = pt(x * PATCH, y * PATCH);
        if (x % 5 == 2)
            c.values[i * BINS + CENTER + 3] = .32f;
        else
            c.values[i * BINS + (i * 79) % (SIDE * 5)] = .19f;
    }

    bool *use = training_mask(&c);

    chosen[2] = (Shift){pt(2.75, 0), .60f, .35f, true};
    confirm_peaks(&c, use, chosen, false);
    cr_assert_eq(chosen[2].d.x, 2.75);
    int supported = 0;

    for (int i = 0; i < N; i++) {
        if (!chosen[i].ok)
            continue;

        cr_assert(use[i]);
        cr_assert_eq((i % W) % 5, 2);
        cr_assert_float_eq(chosen[i].d.x, 3., .26);
        supported++;
    }

    cr_assert_geq(supported, 30);
    rewind_work(NULL);
}

Test(registration, residual_drift_needs_two_disjoint_training_groups) {
    enum { W = 24, H = 20, N = W * H };

    Costs cost = {.w = W,
                  .h = H,
                  .spacing = 1,
                  .origins = temporary(N, sizeof(Point)),
                  .values = temporary(N * BINS, sizeof(float))};

    for (int i = 0; i < N; i++) {
        int x = i % W, y = i / W;

        cost.origins[i] = pt(x * PATCH, y * PATCH);
        int shift = reserved(x, y) ? -4 : 1;

        cost.values[i * BINS + CENTER + shift] = 1.f;
    }

    Matches good = consistent_drift(&cost);

    cr_assert_geq(good.n, 30);

    for (int i = 0; i < good.n; i++) {
        Match m = good.a[i];

        cr_assert_not(reserved((int)m.p.x / PATCH, (int)m.p.y / PATCH));
        cr_assert_float_eq(m.d.x, 1., 1e-7);
        cr_assert_float_eq(m.d.y, 0., 1e-7);
    }

    for (int i = 0; i < N; i++)
        if ((i % W + i / W) % 2) {
            cost.values[i * BINS + CENTER + 1] = 0.f;
            cost.values[i * BINS + CENTER - 1] = 1.f;
        }

    cr_assert_eq(consistent_drift(&cost).n, 0);
    rewind_work(NULL);
}

Test(registration, fallback_keeps_all_neighbours_in_the_estimate) {
    enum { W = 15, H = 36, N = W * H };

    Costs c = {.w = W,
               .h = H,
               .values = temporary(N * BINS, sizeof(float)),
               .origins = temporary(N, sizeof(Point))};
    bool use[N];
    float quality[N];
    Shift previous[N] = {0};

    for (int i = 0; i < N; i++) {
        use[i] = i % 11 != 0;
        quality[i] = .5f + .03f * (float)(i % 9);
        // Keep a gap wider than the full filter between unresolved rows.
        previous[i].ok = i % 4 != 0 || (i / W > 10 && i / W < H - 2);

        for (int j = 0; j < BINS; j++) {
            int x = j % SIDE - SIDE / 2, y = j / SIDE - SIDE / 2;

            c.values[i * BINS + j] = 1.f / (float)(1 + x * x + y * y) + .001f * (float)((j + i) % 17);
        }
    }

    Shift *full = estimate(&c, use, 4., quality, true, -1, NULL);
    Shift *extra = estimate(&c, use, 4., quality, true, -1, previous);

    for (int i = 0; i < N; i++)
        if (use[i] && !previous[i].ok) {
            cr_assert_eq(full[i].ok, extra[i].ok);
            cr_assert_eq(full[i].peak, extra[i].peak);
            cr_assert_eq(full[i].separation, extra[i].separation);
            cr_assert_eq(full[i].d.x, extra[i].d.x);
            cr_assert_eq(full[i].d.y, extra[i].d.y);
        }

    rewind_work(NULL);
}

Test(registration, blocks_without_pixels_do_not_weaken_a_peak) {
    enum { W = 40, H = 40, N = W * H };

    Costs c = {.w = W,
               .h = H,
               .values = temporary(N * BINS, sizeof(float)),
               .origins = temporary(N, sizeof(Point))};
    bool all[N], filled[N];

    for (int i = 0; i < N; i++) {
        all[i] = true;
        filled[i] = i % W < W / 2 || i % 3 == 0;

        if (!filled[i]) {
            c.origins[i] = pt(-1, -1);
            continue;
        }

        for (int j = 0; j < BINS; j++) {
            int x = j % SIDE - SIDE / 2 - 3, y = j / SIDE - SIDE / 2 + 2;

            c.values[i * BINS + j] = .06f / (float)(1 + x * x + y * y);
        }
    }

    Shift *mixed = estimate(&c, all, 4., NULL, true, -1, NULL);
    Shift *alone = estimate(&c, filled, 4., NULL, true, -1, NULL);
    int center = H / 2 * W + W * 3 / 4;

    for (int i = 0; i < N; i++)
        if (filled[i]) {
            cr_assert_eq(mixed[i].ok, alone[i].ok);
            cr_assert_eq(mixed[i].peak, alone[i].peak);
            cr_assert_eq(mixed[i].d.x, alone[i].d.x);
            cr_assert_eq(mixed[i].d.y, alone[i].d.y);
        }

    // The empty blocks among them still learn the move of their surroundings.
    for (int i = center; i < center + 3; i++) {
        cr_assert(mixed[i].ok);
        cr_assert_float_eq(mixed[i].d.x, 3, .01);
        cr_assert_float_eq(mixed[i].d.y, -2, .01);
    }

    rewind_work(NULL);
}

Test(image, blend_levels_preserves_interpolation_and_aliasing) {
    Image weights = image(9, 7), low = image(215, 155), high = image(215, 155), out = image(215, 155);
    size_t n = count_pixels(out);

    for (size_t i = 0; i < count_pixels(weights); i++)
        weights.p[i] = (float)(i % 13) / 13;

    for (size_t i = 0; i < n; i++) {
        low.p[i] = (float)(i % 47);
        high.p[i] = (float)(i % 251);
    }

    double dx = (double)weights.w / out.w, dy = (double)weights.h / out.h;

    blend_levels(weights, out, low, low, high);
    blend_levels(weights, out, high, high, out);

    for (int y = 0; y < out.h; y++)
        for (int x = 0; x < out.w; x++) {
            float a = *at(low, x, y), b = *at(high, x, y);
            float amount = linear(weights, (x + .5) * dx - .5, (y + .5) * dy - .5);
            float first = a + (b - a) * amount;
            *at(low, x, y) = b + (first - b) * amount;
        }

    cr_assert_arr_eq(out.p, low.p, n * sizeof(float));
    rewind_work(NULL);
}

typedef struct {
    int fail;
    int *values[12];
} Pieces;

static void fit_piece(int index, void *arg) {
    Pieces *pieces = arg;
    int *item = temporary(1, sizeof(int));

    *item = index;
    pieces->values[index] = item;
    if (index == pieces->fail)
        reject("bad region %d", index);
}

static void check_pieces(void *arg) {
    Pieces *pieces = arg;

    parallel_for(12, fit_piece, pieces);

    for (int i = 0; i < 12; i++) {
        cr_assert_eq(*pieces->values[i], i);
        discard(pieces->values[i]);
    }
}

Test(registration, parallel_region_failure_rejects_the_whole_scan) {
    app.threads = 4;
    app.active = 1;
    Pieces pieces = {.fail = 4};

    cr_assert_not(attempt(check_pieces, &pieces));
    cr_assert_str_eq(failure_reason(), "bad region 4");
    cr_assert_null(checkpoint());
    pieces.fail = -1;
    cr_assert(attempt(check_pieces, &pieces));
    cr_assert_null(checkpoint());
}

typedef struct {
    bool outage, went_on;
} Loss;

static void lose_piece(int index, void *arg) {
    if (index == 4 && ((Loss *)arg)->outage)
        abandon("Esri did not answer");

    if (index == 4)
        reject("bad region");
}

static void lose_pieces(void *arg) {
    parallel_for(12, lose_piece, arg);
}

static void go_on(void *arg) {
    cr_assert_not(survive(lose_pieces, arg));
    ((Loss *)arg)->went_on = true;
}

static void survive_twice(void *arg) {
    cr_assert(survive(go_on, arg));
}

Test(registration, an_outage_ends_a_scan_that_survives_other_failures) {
    app.threads = 4;
    app.active = 1;
    Loss region = {0}, outage = {.outage = true};

    cr_assert(attempt(survive_twice, &region));
    cr_assert(region.went_on);
    cr_assert_not(attempt(survive_twice, &outage));
    cr_assert_not(outage.went_on);
    cr_assert_str_eq(failure_reason(), "Esri did not answer");
    cr_assert_null(checkpoint());
    // The next scan starts afresh.
    region.went_on = false;
    cr_assert(attempt(survive_twice, &region));
    cr_assert(region.went_on);
}

static void window_pieces(int i, void *arg) {
    Pieces *pieces = arg;

    parallel_for(12, fit_piece, pieces + i);
}

static void nested_windows(void *arg) {
    parallel_for(2, window_pieces, arg);
}

Test(registration, short_strips_share_spare_cores_and_propagate_failures) {
    app.threads = 5;
    app.active = 1;
    omp_set_dynamic(0);
    omp_set_max_active_levels(2);
    int available = 0;
#pragma omp parallel num_threads(2) reduction(+ : available)
    {
#pragma omp parallel num_threads(parallelism()) reduction(+ : available)
        {
            available += parallelism();
        }
    }
    cr_assert_eq(available, app.threads);

    Pieces pieces[2] = {{.fail = -1}, {.fail = 9}};

    cr_assert_not(attempt(nested_windows, pieces));
    cr_assert_str_eq(failure_reason(), "bad region 9");
    cr_assert_null(checkpoint());
    pieces[1].fail = -1;
    cr_assert(attempt(nested_windows, pieces));
    cr_assert_null(checkpoint());
}
