#include "road.h"
#include <cpl_vsi.h>
#include <criterion/criterion.h>
#include <gdal.h>

enum { WIDTH = 3240, HEIGHT = 1620, OFFSET = 2160 };

static void join(void *camera) {
    join_sheets(camera);
}

static void make_sheet(Sheet *s, int offset, int rows) {
    GDALDatasetH ds =
        GDALCreate(GDALGetDriverByName("GTiff"), s->path, s->w, s->h, 1, GDT_Float32, NULL);

    cr_assert_not_null(ds);
    float row[WIDTH];

    for (int y = 0; y < HEIGHT; y++) {
        unsigned state = (unsigned)(y / 27 + 1);

        for (int x = 0; x < WIDTH + offset; x++) {
            if (x % 27 == 0)
                state = 1664525U * state + 1013904223U;

            if (x >= offset)
                row[x - offset] = 175.f + (y < rows ? (float)(state >> 24) / 512.f : 0.f);
        }

        cr_assert_eq(GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, 0, y, WIDTH, 1, row, WIDTH, 1,
                                  GDT_Float32, 0, 0),
                     CE_None);
    }

    GDALClose(ds);
}

Test(registration, faint_overlaps_require_distributed_evidence) {
    GDALAllRegister();
    Sheet sheets[] = {{.path = "/vsimem/a.tif", .name = "a", .w = WIDTH, .h = HEIGHT},
                      {.path = "/vsimem/b.tif", .name = "b", .w = WIDTH, .h = HEIGHT}};
    Camera camera = {.n = 2, .sheet = sheets};

    sheets[0].clip = (Rect){16, 0, OFFSET, HEIGHT};
    sheets[1].clip = (Rect){WIDTH - OFFSET, 0, WIDTH - 16, HEIGHT};
    make_sheet(sheets, 0, HEIGHT);
    make_sheet(sheets + 1, OFFSET, HEIGHT);
    cr_assert(attempt(join, &camera), "%s", failure_reason());
    Point actual = project(sheets[1].transform, pt(OFFSET + 400, 800));

    cr_assert_lt(length(sub(actual, pt(400, 800))), .2);
    cr_assert_gt(sheets[0].clip.right, OFFSET + sheets[1].clip.left);
    cr_assert_eq(sheets[0].clip.left, 16);
    cr_assert_eq(sheets[1].clip.right, WIDTH - 16);
    make_sheet(sheets + 1, OFFSET, HEIGHT / 6);
    cr_assert_not(attempt(join, &camera));
    cr_assert_str_eq(failure_reason(), "no verified overlap between sheets 0 and 1");
    VSIUnlink(sheets[0].path);
    VSIUnlink(sheets[1].path);
    GDALDestroyDriverManager();
}

static void clipped_overlap(float level) {
    GDALAllRegister();
    Sheet sheets[] = {{.path = "/vsimem/a.tif", .name = "a"}, {.path = "/vsimem/b.tif", .name = "b"}};
    Camera camera = {.n = 2, .sheet = sheets};

    for (int i = 0; i < camera.n; i++) {
        sheets[i].w = WIDTH;
        sheets[i].h = HEIGHT;
        sheets[i].clip = (Rect){0, 0, WIDTH, HEIGHT};
        make_sheet(sheets + i, i * OFFSET, HEIGHT);
    }

    // The first copy loses detail at its right edge, inside the common footprint.
    GDALDatasetH ds = GDALOpen(sheets[0].path, GA_Update);

    cr_assert_not_null(ds);
    float flat[162];

    for (int x = 0; x < 162; x++)
        flat[x] = level;

    for (int y = 0; y < HEIGHT; y++)
        cr_assert_eq(GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, WIDTH - 162, y, 162, 1, flat, 162,
                                  1, GDT_Float32, 0, 0),
                     CE_None);

    GDALClose(ds);
    cr_assert(attempt(join, &camera), "%s", failure_reason());
    Point p = project(sheets[1].transform, pt(WIDTH - 100, 800));

    cr_assert_lt(length(sub(p, pt(WIDTH - OFFSET - 100, 800))), 1.);
    cr_assert_gt(sheet_weight(sheets + 1, 10), sheet_weight(sheets, OFFSET + 10));
    int order[2];

    sheet_order(&camera, order, true);
    cr_assert_eq(order[0], 1);
    sheet_order(&camera, order, false);
    cr_assert_eq(order[1], 1);
    cr_assert_eq(sheets[0].clip.left, 0);
    cr_assert_eq(sheets[1].clip.right, WIDTH);
    VSIUnlink(sheets[0].path);
    VSIUnlink(sheets[1].path);
    GDALDestroyDriverManager();
}

Test(registration, preserves_detail_in_overlapping_exposures) {
    clipped_overlap(0);
}

Test(registration, detects_clipping_after_a_change_in_black_level) {
    clipped_overlap(51);
}

Test(registration, joins_out_of_order_sheets_through_their_exposed_ends) {
    GDALAllRegister();
    Sheet sheets[] = {{.path = "/vsimem/w.tif", .name = "w"},
                      {.path = "/vsimem/x.tif", .name = "x"},
                      {.path = "/vsimem/y.tif", .name = "y"},
                      {.path = "/vsimem/z.tif", .name = "z"}};
    const int positions[] = {0, 3, 2, 1};
    Camera camera = {.n = 4, .sheet = sheets};

    for (int i = 0; i < camera.n; i++) {
        sheets[i].w = WIDTH;
        sheets[i].h = HEIGHT;
        sheets[i].clip = (Rect){0, 0, WIDTH, HEIGHT};
        make_sheet(sheets + i, positions[i] * OFFSET, HEIGHT);
    }

    cr_assert(attempt(join, &camera), "%s", failure_reason());

    for (int i = 0; i < camera.n; i++) {
        Point p = pt(positions[i] * OFFSET + 400, 800);

        cr_assert_lt(length(sub(project(sheets[i].transform, p), pt(400, 800))), 1.);
        cr_assert_eq(sheets[i].clarity, 0);
        VSIUnlink(sheets[i].path);
    }

    GDALDestroyDriverManager();
}

// An exposure between two black borders, with open water on one side.
static void expose(const Sheet *s, int top, int bottom, int shore) {
    GDALDatasetH ds = GDALCreate(GDALGetDriverByName("GTiff"), s->path, s->w, s->h, 1, GDT_Byte, NULL);

    cr_assert_not_null(ds);
    unsigned char row[WIDTH];

    for (int y = 0; y < s->h; y++) {
        for (int x = 0; x < s->w; x++)
            row[x] = y >= top && y < bottom && x < shore ? 120 : 2;

        cr_assert_eq(GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, 0, y, s->w, 1, row, s->w, 1,
                                  GDT_Byte, 0, 0),
                     CE_None);
    }

    GDALClose(ds);
}

typedef struct {
    Camera camera;
    Bounds covered;
} Gate;

static void measure_gate(void *arg) {
    Gate *g = arg;

    g->covered = film_extent(&g->camera);
    Bounds gate = exposed_band(&g->camera, &g->covered);

    cr_assert_float_eq(gate.top, 200, 16);
    cr_assert_float_eq(gate.bottom, 1400, 16);
    cr_assert_eq(gate.left, 0);
    cr_assert_eq(gate.right, g->camera.n * WIDTH);
}

Test(registration, dark_or_loose_sheets_do_not_change_the_gate) {
    GDALAllRegister();
    Sheet sheets[] = {{.path = "/vsimem/land.tif",
                       .w = WIDTH,
                       .h = HEIGHT,
                       .clip = {0, 0, WIDTH, HEIGHT},
                       .transform = {{1, 0, 0, 0, 1, 0, 0, 0, 1}}},
                      {.path = "/vsimem/sea.tif",
                       .w = WIDTH,
                       .h = HEIGHT,
                       .clip = {0, 0, WIDTH, HEIGHT},
                       .transform = {{1, 0, -WIDTH, 0, 1, 0, 0, 0, 1}}}};
    Gate g = {.camera = {.n = 1, .sheet = sheets}};

    expose(sheets, 200, 1400, WIDTH / 2);
    expose(sheets + 1, 200, 1400, 0);
    cr_assert(attempt(measure_gate, &g), "%s", failure_reason());
    cr_assert_float_eq(g.covered.top, 200, 16);

    // The sheet with land is trimmed. The black one still has to be checked.
    g.camera.n = 2;
    sheets[0].clip.top = 200;
    sheets[0].clip.bottom = 1400;
    cr_assert(attempt(measure_gate, &g), "%s", failure_reason());
    cr_assert_eq(g.covered.top, 0);
    cr_assert_eq(g.covered.bottom, HEIGHT);
    VSIUnlink(sheets[0].path);
    VSIUnlink(sheets[1].path);
    GDALDestroyDriverManager();
}

enum StripImage { EMPTY, TEXTURE, GAP_IN_CENTER, WRONG_FOOTPRINT, SIDE_VIEW };

// Where a strip really lies whose footprint is off and turned by 4 degrees.
static Point displaced(Point p, Point center) {
    Point d = sub(p, center);

    return add(center, pt(d.x * cos(.07) - d.y * sin(.07) + 15, d.x * sin(.07) + d.y * cos(.07) - 18));
}

static void sweep(void *arg) {
    enum StripImage pattern = *(const enum StripImage *)arg;

    enum { W = 196, H = 48, M = 378 };

    const int PAD = pattern == EMPTY || pattern == WRONG_FOOTPRINT ? 64 : 24;
    Image film = image(W, H), map = image(M + 2 * PAD, H + 2 * PAD);
    Bounds box = {0, 0, W * 16, H * 16};
    Camera c = {.theta = .607,
                .span = {M * 4, H * 4},
                .bounds = {box.left, box.top, box.right, box.bottom},
                .axis = identity(),
                .camera = identity()};
    double side = pattern == SIDE_VIEW ? .4 : 0, half = tan(c.theta);

    // Turn the plane of the map until it faces the middle of the sweep.
    if (side > 0) {
        double left = tan(side - c.theta), right = tan(side + c.theta), x = c.span.x / 2;
        Matrix ground = {{(right - left) / c.span.x, 0, left, 0, 1, -c.span.y / 2, 0, 0, 1}};
        Matrix turn = {{cos(side), 0, -sin(side), 0, 1, 0, sin(side), 0, cos(side)}};
        Matrix view = {{x / half, 0, x, 0, 1, c.span.y / 2, 0, 0, 1}};

        c.camera = compose(view, compose(turn, ground));
        c.curve = 1e-12;
    }

    if (pattern) {
        unsigned seed = 36;

        for (size_t i = 0; i < count_pixels(map); i++) {
            seed = seed * 1664525U + 1013904223U;
            map.p[i] = (float)(seed >> 24) - (pattern == WRONG_FOOTPRINT ? 127.5f : 0);
        }

        gaussian(map, map, 1.5, 0, false);

        for (int j = 0; j < H; j++)
            for (int i = 0; i < W; i++) {
                if ((pattern == GAP_IN_CENTER || pattern == WRONG_FOOTPRINT) && i >= W / 3 &&
                    i < 2 * W / 3)
                    continue;

                double a = ((i + .5) / W - .5) * 2 * c.theta;
                double x = (.5 - .5 * tan(a) / tan(c.theta)) * M;
                double y = H * .5 - (j + .5 - H * .5) * cos(.7 * c.theta) / cos(a);
                Point p = mul(out_of_view(&c, pt(x * 4, y * 4)), .25);

                if (pattern == WRONG_FOOTPRINT)
                    p = displaced(p, pt(M / 2, H / 2));

                *at(film, i, j) = linear(map, p.x + PAD - .5, p.y + PAD - .5);
            }
    }

    Frame frame = {.camera = c};
    Point pad = pt(PAD * 16, PAD * 16);

    if (pattern == EMPTY || pattern == WRONG_FOOTPRINT) {
        const Image strip[] = {film, film}, plan[] = {map, map};
        Position part[2];

        cr_assert_eq(place_strip(&frame, box, box.right, 1, strip, plan, pad, part), pattern != EMPTY);
        c = frame.camera;

        for (int i = 0; i < 5 && pattern; i++) {
            Point raw = pt(W * 16 * (i + .5) / 5, H * 8);
            double x = .5 - .5 * tan((2 * i - 4) / 5. * c.theta) / tan(c.theta);
            Point p = project(inverse(c.axis), out_of_view(&c, film_view(&c, raw)));

            cr_assert_lt(length(sub(mul(p, .25), displaced(pt(x * M, H / 2), pt(M / 2, H / 2)))), 5);
        }
    }

    if (pattern == WRONG_FOOTPRINT)
        return;

    int n = match_strip(&frame, box, box.right, 1, film, map, pad);

    if (pattern == EMPTY) {
        cr_assert_eq(n, 0);

        return;
    }

    c = frame.camera;

    // The centre gap needs guidance to recover a majority of sections.
    // It must keep its overlap constraints even after that recovery.
    cr_assert_eq(frame.guided, pattern == GAP_IN_CENTER);
    cr_assert_geq(2 * n, 15);
    cr_assert(c.flip);
    cr_assert_gt(frame.anchor.x, 0.);
    cr_assert_lt(frame.anchor.x, M * 16.);
    cr_assert_float_eq(frame.anchor.y, H * 8., H * 2.);
    if (pattern == GAP_IN_CENTER)
        cr_assert_gt(fabs(frame.anchor.x - M * 8.), M);

    Point left = out_of_view(&c, pt(0, H * 2)), right = out_of_view(&c, pt(M * 4, H * 2));

    cr_assert_float_eq((right.x - left.x) / (M * 4), 1., .04);
    if (pattern == SIDE_VIEW)
        return;

    cr_assert_float_eq(c.camera.v[0], 1., .04);
    cr_assert_float_eq(c.camera.v[4], 1., .05);
}

Test(registration, places_a_sweep_that_looks_to_one_side) {
    enum StripImage texture = SIDE_VIEW;

    cr_assert(attempt(sweep, &texture), "%s", failure_reason());
}

Test(registration, overview_sizing_preserves_the_entire_negative) {
    Bounds large = {-60000, 300, 60000, 6700};

    cr_assert_eq(overview_factor(large, 6100.), 2);
    cr_assert_eq(overview_factor(large, 1600.), 4);
    Bounds exact = {-10000, 0, 90000, 6000};

    cr_assert_eq(overview_factor(exact, 6000.), 1);
    exact.right += 100;
    cr_assert_eq(overview_factor(exact, 6000.), 2);
}

Test(registration, follows_panorama_scale_from_center_to_edges) {
    enum StripImage texture = TEXTURE;

    cr_assert(attempt(sweep, &texture), "%s", failure_reason());
    texture = EMPTY;
    cr_assert(attempt(sweep, &texture), "%s", failure_reason());
}

Test(registration, calibrates_on_a_visible_section_when_the_middle_is_empty) {
    enum StripImage texture = GAP_IN_CENTER;

    cr_assert(attempt(sweep, &texture), "%s", failure_reason());
}

Test(registration, places_a_strip_with_an_empty_middle_far_from_its_footprint) {
    enum StripImage texture = WRONG_FOOTPRINT;

    cr_assert(attempt(sweep, &texture), "%s", failure_reason());
}

Test(registration, finds_the_end_of_an_exposure_on_grey_film) {
    Image a = image(480, 120);

    // Picture, unexposed film with some fog, and the next exposure.
    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w; x++)
            *at(a, x, y) =
                x < 200 || x > 320 ? 90.f + (float)((x * 7 + y * 5) % 60) : 25.f + (float)(x % 2);

    cr_assert_eq(gutter_margin(a, true), 280);
    cr_assert_eq(gutter_margin(a, false), 321);

    // A lake with a slanted shore is part of the picture.
    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w; x++)
            *at(a, x, y) = x < 200 + y || x > 320 ? 90.f + (float)((x * 7 + y * 5) % 60) : 25.f;

    cr_assert_eq(gutter_margin(a, true), 0);
    discard(a.p);
}

Test(registration, detects_only_a_straight_unexposed_margin) {
    Image preview = image(480, 120);

    for (int y = 0; y < preview.h; y++)
        for (int x = 0; x < preview.w; x++)
            *at(preview, x, y) = x < 190 ? 90.f : 0.f;

    *at(preview, 304, 28) = 255.f;
    int width = blank_margin(preview, true);

    cr_assert_leq(width, 290);
    cr_assert_gt(width, 280);
    cr_assert_eq(blank_margin(preview, false), 0);

    for (int y = 0; y < preview.h; y++)
        for (int x = 190; x < preview.w; x++)
            *at(preview, x, y) = 7.f;

    cr_assert_eq(blank_margin(preview, true), 0);

    for (int y = 0; y < preview.h; y++)
        for (int x = 190; x < preview.w; x++)
            *at(preview, x, y) = x < 190 + y ? 21.f : 0.f;

    cr_assert_eq(blank_margin(preview, true), 0);
    discard(preview.p);
}

Test(registration, finds_the_main_exposure_beyond_a_detached_wedge) {
    Image a = image(480, 120);

    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w; x++)
            if (x < 340 || (x > 390 + y / 3 && x < 448) || x >= 470)
                *at(a, x, y) = 120;

    cr_assert_eq(blank_margin(a, true), 138);
    cr_assert_eq(blank_margin(a, false), 0);
    discard(a.p);
}

Test(registration, detects_an_outer_black_leader_without_cutting_dark_scene_rows) {
    Image a = image(280, 200);
    Rect original = {50, 75, 610, 475};

    for (int y = 30; y < a.h; y++)
        for (int x = 0; x < a.w; x++)
            *at(a, x, y) = y > 60 && y < 90 ? 0.f : 95.f;

    Rect box = exposure_rows(a, original);

    cr_assert_eq(box.top, 75 + 2 * (30 - 2));
    cr_assert_eq(box.bottom, original.bottom);
    cr_assert_eq(box.left, original.left);
    cr_assert_eq(box.right, original.right);

    for (int y = 0; y < 30; y++)
        for (int x = 0; x < a.w; x++)
            *at(a, x, y) = 2.f;

    cr_assert_eq(exposure_rows(a, original).top, original.top);
    rewind_work(NULL);
}

Test(registration, perpendicular_scanner_margins_do_not_displace_each_other) {
    Image scan = image(480, 240);

    for (int y = 22; y < scan.h; y++)
        for (int x = 50; x < scan.w; x++)
            *at(scan, x, y) = 130;

    cr_assert_eq(blank_margin(scan, false), 48);
    Rect box = exposure_rows(scan, (Rect){0, 0, 480, 240});

    cr_assert_eq(box.top, 20);

    for (int y = 22; y < 100; y++)
        for (int x = 50; x < scan.w; x++)
            *at(scan, x, y) = 0;

    cr_assert_eq(blank_margin(scan, false), 0);
    rewind_work(NULL);
}

Test(registration, distinguishes_detached_print_from_faint_photographic_detail) {
    Image scan = image(1024, 200);

    for (int y = 0; y < scan.h; y++)
        for (int x = 0; x < scan.w; x++) {
            if (x >= 160)
                *at(scan, x, y) = (float)(65 + (x + y) % 80);
            else if (x >= 55 && x < 156 && y >= 134 && y < 171)
                *at(scan, x, y) = (y == 134 || y == 170) ? 128.f : 255.f;
        }

    cr_assert_eq(blank_margin(scan, false), 158);
    cr_assert_eq(blank_margin(scan, true), 0);

    // The same outline containing real, low-level texture stays intact.
    for (int y = 135; y < 170; y++)
        for (int x = 55; x < 156; x++)
            *at(scan, x, y) = (float)(11 + (x + y) % 9);

    cr_assert_eq(blank_margin(scan, false), 0);
    rewind_work(NULL);
}

static void crossing_roads(bool dark) {
    enum { N = 1440, COUNT = 64 };

    GDALAllRegister();
    Sheet sheet = {
        .path = "/vsimem/roads.tif", .w = N, .h = N, .clip = {0, 0, N, N}, .transform = identity()};
    GDALDatasetH ds = GDALCreate(GDALGetDriverByName("GTiff"), sheet.path, N, N, 1, GDT_Byte, NULL);

    cr_assert_not_null(ds);
    unsigned char row[N];

    // Two perpendicular ridges, shifted two metres along each axis.
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++)
            row[x] = (abs(x - 727) <= 2 || abs(y - 243) <= 2) != dark ? 210 : 40;

        cr_assert_eq(
            GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, 0, y, N, 1, row, N, 1, GDT_Byte, 0, 0),
            CE_None);
    }

    GDALClose(ds);
    Film film = {.id = "crossing"};
    Frame f = {.film = &film,
               .camera = {.sheet = &sheet,
                          .n = 1,
                          .theta = .0001,
                          .span = {36, 36},
                          .bounds = {0, 0, N, N},
                          .camera = identity(),
                          .grid = new_grid(14, 14, pt(0, 0), GAP)}};
    RoadData roads_here = {.n = COUNT, .section = temporary(COUNT, sizeof(Section))};

    for (int i = 0; i < COUNT; i++) {
        Section *s = roads_here.section + i;

        s->key = 5 * (i + 1) + (i < COUNT / 2);
        s->center = pt(72, 24);
        s->normal = i < COUNT / 2 ? pt(1, 0) : pt(0, 1);

        for (int j = 0; j < SLICES; j++)
            s->path[j] = add(s->center, mul(pt(s->normal.y, s->normal.x), (j - 12) / 3.));
    }

    // Only the vertical road is available for fitting.
    int node = 2 * f.camera.grid.w + 6;
    Point *parallel = road_motion(&f, &roads_here, true);

    cr_assert_eq(length(parallel[node]), 0.);
    constrain_lines(&f, &roads_here, NULL);
    cr_assert_eq(length(f.camera.grid.v[node]), 0.);

    for (int i = COUNT / 2; i < COUNT; i++)
        roads_here.section[i].key++;

    app.threads = 1;
    Point *crossing = road_motion(&f, &roads_here, true);

    cr_assert_lt(length(sub(crossing[node], pt(2, -2))), .5);
    cr_assert_leq(length(crossing[node]), 3.);
    app.threads = 4;
    Point *threaded = road_motion(&f, &roads_here, true);

    cr_assert_arr_eq(crossing, threaded, area(f.camera.grid.w, f.camera.grid.h) * sizeof(Point));

    for (int pass = 0; pass < 2; pass++) {
        f.scale = pt(3, 3);
        app.threads = 1;
        Point *serial = road_motion(&f, &roads_here, pass != 0);

        app.threads = 4;
        Point *parallel_field = road_motion(&f, &roads_here, pass != 0);

        cr_assert_arr_eq(serial, parallel_field, area(f.camera.grid.w, f.camera.grid.h) * sizeof(Point));
    }

    constrain_lines(&f, &roads_here, NULL);
    Point measured = mul(f.camera.grid.v[node], 10.);

    cr_assert_gt(measured.x, 0.);
    cr_assert_lt(measured.y, 0.);
    cr_assert_lt(length(sub(measured, pt(2, -2))), hypot(2., 2.));

    rewind_work(NULL);
    VSIUnlink(sheet.path);
    GDALDestroyDriverManager();
}

Test(registration, native_correction_requires_independent_directions) {
    crossing_roads(false);
}

Test(registration, native_correction_measures_dark_roads_on_light_ground) {
    crossing_roads(true);
}

Test(registration, coarse_training_keeps_the_verification_grid_separate) {
    Frame f = {.w = 7200, .h = 6912, .scale = {42, 35}};
    int step = training_step(&f);

    cr_assert_eq(step, 2);

    for (int y = 0; y < 12; y++)
        for (int x = 0; x < 12; x++)
            cr_assert_eq(reserved(x, y), reserved(x / step * step, y / step * step));

    f.scale.y = 18;
    cr_assert_eq(training_step(&f), 1);
    f.scale.y = 35;
    f.panorama = true;
    cr_assert_eq(training_step(&f), 1);
    f.panorama = false;
    f.w = 1200;
    cr_assert_eq(training_step(&f), 1);
}

// Observe the same texture through a 70 m detector and a 10 m map.
// A two-cell translation must still fail the ordinary precision limits.
static void coarse_exposure(void *arg) {
    enum { W = 1008, H = 672, SCALE = 7 };

    Image map = image(W, H);
    unsigned seed = 7;

    for (size_t i = 0; i < count_pixels(map); i++) {
        seed = 1664525U * seed + 1013904223U;
        map.p[i] = 24.f + (float)(seed >> 24) * .8f;
    }

    gaussian(map, map, 1.5, 0, false);
    Image original = reduce_image(map, SCALE);
    Sheet sheet = {.w = original.w,
                   .h = original.h,
                   .clip = {0, 0, original.w, original.h},
                   .transform = identity()};

    match_aperture(map, SCALE);
    Frame f = {.w = W,
               .h = H,
               .core = {0, 0, W, H},
               .sheets = &original,
               .reference = map,
               .scale = {10 * SCALE, 10 * SCALE},
               .ground = {{10, 0, 0, 0, 10, 0, 0, 0, 1}},
               .camera = {.sheet = &sheet,
                          .n = 1,
                          .theta = .0001,
                          .span = {W / 4, H / 4},
                          .bounds = {-.5, -.5, original.w - .5, original.h - .5},
                          .camera = identity()}};

    f.camera.camera.v[2] = *(const double *)arg / 4;
    Point control = {-500, -500};
    Tree *controls = tree_build(&control, 1);
    Evidence groups[3];
    Matches streets[2] = {0};

    for (int j = 0; j < 3; j++)
        groups[j] = new_evidence(area(W / PATCH, H / PATCH));

    image_checks(&f, controls, groups, streets);

    for (int j = 0; j < 3; j++)
        for (int pass = 0; pass < 2; pass++) {
            Observations v = groups[j].pass[pass];
            int n = 0;

            for (int i = 0; i < groups[j].count; i++)
                if (v.good[i])
                    v.err[n++] = v.err[i];

            cr_assert_geq(n, 30);
            if (!accuracy(v.err, n).within)
                reject("displaced detector");
        }
}

Test(registration, matches_area_samples_without_hiding_a_shift) {
    double offset = 0.;

    cr_assert(attempt(coarse_exposure, &offset), "%s", failure_reason());
    offset = 2.;
    cr_assert_not(attempt(coarse_exposure, &offset));
}

Test(registration, aperture_preserves_reference_gaps_and_finer_resolution) {
    Image a = image(48, 48);

    for (size_t i = 0; i < count_pixels(a); i++)
        a.p[i] = 42.f;

    *at(a, 12, 12) = 0;
    *at(a, 16, 16) = 1;
    match_aperture(a, .5);
    cr_assert_eq(*at(a, 12, 12), 0);
    cr_assert_eq(*at(a, 13, 12), 42);
    match_aperture(a, 6);
    cr_assert_eq(*at(a, 12, 12), 0);
    cr_assert_eq(*at(a, 16, 16), 1);
    cr_assert_float_eq(*at(a, 13, 12), 42, .001);
    rewind_work(NULL);
}

static void check_twice(void *arg) {
    Frame *frame = arg;
    Point control = {-500, -500};
    Tree *controls = tree_build(&control, 1);
    Matches streets[2] = {0};
    Evidence groups[3];

    frame->reference = render(frame, 1, false);

    for (int j = 0; j < 3; j++)
        groups[j] = new_evidence(area(frame->w / PATCH, frame->h / PATCH));

    image_checks(frame, controls, groups, streets);
    cr_assert_neq(streets[0].a, streets[1].a);

    for (int pass = 0; pass < 2; pass++)
        cr_assert_geq(streets[pass].n, 30);

    for (int j = 0; j < 3; j++) {
        Evidence *e = &groups[j];

        cr_assert_neq(e->pass[0].good, e->pass[1].good);
        cr_assert_neq(e->pass[0].observed, e->pass[1].observed);
        cr_assert_neq(e->pass[0].err, e->pass[1].err);

        for (int pass = 0; pass < 2; pass++) {
            int matches = 0;

            for (int i = 0; i < e->count; i++) {
                cr_assert(reserved((int)e->xy[i].x / PATCH, (int)e->xy[i].y / PATCH));
                if (e->pass[pass].good[i]) {
                    cr_assert_lt(e->pass[pass].err[i], 1.);
                    matches++;
                }
            }

            cr_assert_geq(matches, 30);
        }
    }
}

static void short_drift(void *unused) {
    enum { W = 576, H = 432 };

    Image map = image(W, H);
    unsigned state = 39;

    for (size_t i = 0; i < count_pixels(map); i++) {
        state = state * 1664525U + 1013904223U;
        map.p[i] = (float)(state >> 25) + 48.f;
    }

    gaussian(map, map, 1., 0, false);
    Sheet sheet = {.w = W, .h = H, .clip = {0, 0, W, H}, .transform = identity()};
    Frame frame = {.w = W,
                   .h = H,
                   .panorama = true,
                   .narrow = true,
                   .scale = {2.5, 2.5},
                   .sheets = &map,
                   .reference = map,
                   .detail = resize(map, W * 2, H * 2),
                   .camera = {.sheet = &sheet,
                              .n = 1,
                              .theta = .0001,
                              .span = {W / 4, H / 4},
                              .bounds = {-.5, -.5, W - .5, H - .5},
                              .camera = identity(),
                              .grid = new_grid(W / GAP + 2, H / GAP + 2, pt(0, 0), GAP)}};
    Grid grid = frame.camera.grid;
    Point *motion = temporary(area(grid.w, grid.h), sizeof(Point));

    for (int direction = -1; direction <= 1; direction += 2) {
        frame.camera.camera.v[2] = .25 * direction;
        refine_exposure(&frame, motion);
        Point d = motion[(grid.h / 2) * grid.w + grid.w / 2];

        cr_assert_lt(d.x * direction, -5.);
        cr_assert_lt(fabs(d.y), .5);
    }
}

Test(registration, short_sweeps_correct_remaining_motion_in_either_direction) {
    cr_assert(attempt(short_drift, NULL), "%s", failure_reason());
}

Test(registration, both_passes_measure_the_held_out_blocks) {
    enum { W = 576, H = 432 };

    GDALAllRegister();
    Sheet sheet = {
        .path = "/vsimem/checks.tif", .w = W, .h = H, .clip = {0, 0, W, H}, .transform = identity()};
    GDALDatasetH ds = GDALCreate(GDALGetDriverByName("GTiff"), sheet.path, W, H, 1, GDT_Byte, NULL);

    cr_assert_not_null(ds);
    unsigned state = 7;

    for (int y = 0; y < H; y++) {
        unsigned char row[W];

        for (int x = 0; x < W; x++) {
            state = 1664525U * state + 1013904223U;
            row[x] = (unsigned char)(32 + (state >> 25));
        }

        cr_assert_eq(
            GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, 0, y, W, 1, row, W, 1, GDT_Byte, 0, 0),
            CE_None);
    }

    GDALClose(ds);
    Frame frame = {.w = W,
                   .h = H,
                   .core = {0, 0, W, H},
                   .scale = {10, 10},
                   .ground = identity(),
                   .camera = {.sheet = &sheet,
                              .n = 1,
                              .theta = .0001,
                              .span = {W / 4, H / 4},
                              .bounds = {-.5, -.5, W - .5, H - .5},
                              .camera = identity()}};

    cr_assert(attempt(check_twice, &frame), "%s", failure_reason());
    VSIUnlink(sheet.path);
    GDALDestroyDriverManager();
}

Test(registration, repeated_windows_preserve_fractional_crops_and_camera_updates) {
    // The fine scale is wider than a single film read. Shifting the camera
    // moves its crop without changing the original sheet or its resolution.
    enum { W = 66003, H = 139, PATCH_WIDTH = 1024 };

    GDALAllRegister();
    Sheet sheets[] = {
        {.path = "/vsimem/left.tif", .w = W, .h = H, .clip = {0, 0, 450, H}, .transform = identity()},
        {.path = "/vsimem/right.tif",
         .w = W,
         .h = H,
         .clip = {450, 0, PATCH_WIDTH, H},
         .transform = identity()}};

    for (int i = 0; i < 2; i++) {
        GDALDataType type = i ? GDT_UInt16 : GDT_Byte;
        GDALDatasetH ds = GDALCreate(GDALGetDriverByName("GTiff"), sheets[i].path, W, H, 1, type, NULL);

        cr_assert_not_null(ds);
        uint16_t row[PATCH_WIDTH];

        for (int y = 0; y < H; y++) {
            for (int x = 0; x < PATCH_WIDTH; x++)
                row[x] = (uint16_t)(i ? (x * 61 + y * 139) % 65535 : (x * 17 + y * 5) % 251);

            cr_assert_eq(GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, 0, y, PATCH_WIDTH, 1, row,
                                      PATCH_WIDTH, 1, GDT_UInt16, 0, 0),
                         CE_None);
        }

        GDALClose(ds);
    }

    Frame frame = {.w = 128,
                   .h = 16,
                   .camera = {.sheet = sheets,
                              .n = 2,
                              .theta = .27,
                              .span = {32, 4},
                              .bounds = {0, 0, 900, H},
                              .camera = identity()}};
    struct FilmWindow *windows = NULL;

    for (int i = 0; i < 6; i++) {
        double pitch = i % 2 ? .5 : 1.;

        frame.camera.camera.v[2] = (i / 2) % 2;
        frame.camera.camera.v[0] = i >= 4 ? .95 : 1.;
        frame.windows = NULL;
        Image direct = render(&frame, pitch, false);

        frame.windows = &windows;
        Image saved = render(&frame, pitch, false);
        struct FilmWindow *head = windows;

        cr_assert_not_null(head);
        Image replay = render(&frame, pitch, false);

        cr_assert_eq(head, windows);
        cr_assert_arr_eq(direct.p, saved.p, count_pixels(direct) * sizeof(float));
        cr_assert_arr_eq(direct.p, replay.p, count_pixels(direct) * sizeof(float));
        rewind_work(NULL);
    }

    free_windows(windows);
    VSIUnlink(sheets[0].path);
    VSIUnlink(sheets[1].path);
    GDALDestroyDriverManager();
}

// At five metres per sample these ridges are ten metres apart.
// Only the middle block is available for fitting.
static Point ridge_shift(int column, double prior, bool dark_map, bool dark_film) {
    enum { N = 288, SIDE_NODES = 14 };

    Sheet sheet = {.w = N, .h = N, .clip = {0, 0, N, N}, .transform = identity()};
    Image film = image(N, N);
    Frame f = {.w = N / 2,
               .h = N / 2,
               .scale = {5, 5},
               .detail = image(N, N),
               .sheets = &film,
               .camera = {.sheet = &sheet,
                          .n = 1,
                          .theta = .0001,
                          .span = {36, 36},
                          .bounds = {-.5, -.5, N - .5, N - .5},
                          .camera = identity(),
                          .grid = new_grid(SIDE_NODES, SIDE_NODES, pt(0, 0), GAP)}};

    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            bool line = y > 10 && y < 85;
            *at(film, x, y) = (line && x == column + 2) != dark_film ? 210 : 35;
            *at(f.detail, x, y) = (line && x == column) != dark_map ? 210 : 35;
        }

    Point d[SIDE_NODES * SIDE_NODES];

    for (int i = 0; i < SIDE_NODES * SIDE_NODES; i++)
        d[i] = pt(prior, 0);

    refine_ridges(&f, d);
    Point value = d[2 * SIDE_NODES + column / (2 * GAP)];

    rewind_work(NULL);

    return value;
}

Test(registration, only_corrects_ridges_when_the_training_measurements_agree) {
    Point shift = ridge_shift(144, 10, false, false);

    cr_assert_gt(shift.x, 0.);
    cr_assert_leq(shift.x, 10.);
    cr_assert_float_eq(shift.y, 0., .01, "motion %.5f %.5f", shift.x, shift.y);
    cr_assert_eq(length(ridge_shift(144, -10, false, false)), 0.);
    cr_assert_eq(length(ridge_shift(48, 10, false, false)), 0.);
}

Test(registration, dark_lines_need_the_same_polarity_and_independent_motion) {
    Point dark = ridge_shift(144, 10, true, true);

    cr_assert_gt(dark.x, 0.);
    cr_assert_leq(dark.x, 10.);
    cr_assert_eq(length(ridge_shift(144, 10, true, false)), 0.);
    cr_assert_eq(length(ridge_shift(144, 10, false, true)), 0.);
    cr_assert_eq(length(ridge_shift(144, -10, true, true)), 0.);
    cr_assert_eq(length(ridge_shift(48, 10, true, true)), 0.);
}

Test(registration, one_direction_without_an_anchor_does_not_move_the_camera) {
    cr_assert_eq(length(ridge_shift(144, 0, false, false)), 0.);
    cr_assert_lt(length(ridge_shift(144, .1, false, false)), .1);
}

Test(registration, a_small_road_prediction_still_needs_measured_image_support) {
    Point movement = ridge_shift(144, 4, false, false);

    cr_assert_gt(movement.x, 0.);
    cr_assert_lt(movement.x, 10.);
    cr_assert_eq(length(ridge_shift(144, -4, false, false)), 0.);
    cr_assert_eq(length(ridge_shift(144, 4, true, false)), 0.);
    cr_assert_eq(length(ridge_shift(48, 4, false, false)), 0.);
}

// At this spacing a map sample covers two sensor pixels on each axis.
Test(registration, shadow_reconstruction_keeps_blank_and_exposed_regions) {
    enum { W = 96, H = 48 };

    Sheet sheet = {.w = W, .h = H, .clip = {0, 0, W, H}, .transform = identity()};
    Image film = image(W, H);
    Frame f = {.w = W / 2,
               .h = H / 2,
               .scale = {5, 5},
               .sheets = &film,
               .camera = {.sheet = &sheet,
                          .n = 1,
                          .theta = .0001,
                          .span = {12, 6},
                          .bounds = {-.5, -.5, W - .5, H - .5},
                          .camera = identity()}};

    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            *at(film, x, y) = x < 32 ? 0.f : x < 64 ? (x % 4 < 2 ? 1.f : 3.f) : 120.f;

    f.shadows = true;
    Image photo = render(&f, 1., false);

    for (int y = 1; y < photo.h - 1; y++) {
        cr_assert_leq(*at(photo, 6, y), BLACK);
        cr_assert_gt(*at(photo, 22, y), 1.f);
        cr_assert_lt(*at(photo, 22, y), 4.f);
        cr_assert_float_eq(*at(photo, 41, y), 120.f, .001f);
    }

    rewind_work(NULL);
}

// Black forest in the middle of the picture is film with nothing on it. The
// same black at the edge may be the border. The gate is common to all sheets,
// so picture that one sheet has beyond it still counts.
Test(registration, black_film_is_missing_only_at_the_edge_of_the_picture) {
    enum { W = 400, H = 400 };

    Sheet sheet = {.w = W, .h = H, .clip = {0, 0, W, H}, .transform = identity()};
    Image film = image(W, H);
    // The frame reaches 20 pixels beyond the gate at the top and the bottom.
    Frame f = {.origin = {0, -20},
               .w = W / 2,
               .h = H / 2 + 40,
               .scale = {5, 5},
               .sheets = &film,
               .camera = {.sheet = &sheet,
                          .n = 1,
                          .theta = .0001,
                          .span = {50, 50},
                          .bounds = {-.5, 39.5, W - .5, 359.5},
                          .camera = identity()}};

    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int edge = imin(y, H - 1 - y);
            bool forest = x > 150 && x < 250 && edge > 150;

            *at(film, x, y) = (edge >= 40 && edge < 56) || forest ? 0.f : 120.f;
        }

    bool exposed = false;
    Image photo = develop(&f, 1., false, &exposed);

    cr_assert(exposed);
    cr_assert_eq(*at(photo, 100, 120), BLACK);
    cr_assert_float_eq(*at(photo, 100, 60), 120.f, .001f);

    for (int side = 0; side < 2; side++) {
        cr_assert_eq(*at(photo, 100, side ? 24 : 215), 0.f);
        cr_assert_float_eq(*at(photo, 100, side ? 10 : 229), 120.f, .001f);
    }

    rewind_work(NULL);
}

// A block of black forest can be matched by the clearings in it. Black alone
// has nothing to match, even though it is picture.
Test(registration, a_block_needs_more_than_black_film) {
    enum { N = 9 * PATCH };

    Image map = image(N, N), film = image(N, N);

    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            bool half = x < N / 2, clearing = half ? x % 4 < 2 : x % 12 == 0;

            *at(map, x, y) = 60.f + (float)(x * 7 % 13 + y * 5 % 11);
            *at(film, x, y) = clearing ? *at(map, x, y) : BLACK;
        }

    Costs c = correlate(map, film, 10, BASIC, false, 10);
    int left = 0, right = 0;

    for (int j = 0; j < c.h; j++)
        for (int i = 0; i < c.w; i++) {
            left += i < 4 && c.origins[j * c.w + i].x >= 0;
            right += i > 4 && c.origins[j * c.w + i].x >= 0;
        }

    cr_assert_gt(left, 0);
    cr_assert_eq(right, 0);
    rewind_work(NULL);
}

// Shadows on the map are black in single pixels. They are picture as well, and
// a block with a few of them keeps its place. Black alone has no detail.
Test(registration, a_shadow_on_the_map_costs_no_block) {
    enum { N = 9 * PATCH };

    Image map = image(N, N), film = image(N, N);

    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            bool shadow = x < N / 2 ? x % 12 == 5 && y % 12 == 5 : x % 12 != 0;

            *at(film, x, y) = 60.f + (float)(x * 7 % 13 + y * 5 % 11);
            *at(map, x, y) = shadow ? 0.f : *at(film, x, y);
        }

    int left = 0, right = 0;

    for (int held = 0; held < 2; held++) {
        Costs plain = correlate(film, film, 5, PRECISE, held, 10);
        Costs dark = correlate(map, film, 5, PRECISE, held, 10);

        for (int i = 0; i < dark.w * dark.h; i++) {
            int x = i % dark.w * dark.patch;

            if (plain.origins[i].x < 0 || (x < N / 2 && x + dark.patch > N / 2))
                continue;

            bool known = dark.origins[i].x >= 0;

            cr_assert_eq(known, x < N / 2);
            left += known;
            right += !known;
        }
    }

    cr_assert_gt(left, 0);
    cr_assert_gt(right, 0);
    rewind_work(NULL);
}

// One black pixel on the map marks the patches that hold it or lie within the
// reach of their search in fine pixels, and no others.
Test(registration, black_on_the_map_marks_the_patches_beside_it) {
    Image map = image(12 * PATCH, 12 * PATCH);
    Costs grid = {.w = 6, .h = 6, .patch = PATCH, .reach = 10};

    grid.origins = temporary(36, sizeof(Point));

    for (size_t i = 0; i < count_pixels(map); i++)
        map.p[i] = 50;

    for (int i = 0; i < 36; i++)
        grid.origins[i] = i == 9 ? pt(-1, -1) : pt(i % 6 * PATCH, i / 6 * PATCH);

    // Ten fine pixels right of the patch in column 1, far from the rows around.
    *at(map, 4 * PATCH + 10, 5 * PATCH) = 0;
    Costs marked = shaded_patches(grid, map, 2);

    for (int i = 0; i < 36; i++)
        cr_assert_eq(marked.origins[i].x >= 0, i == 13 || i == 14, "%d", i);

    cr_assert_eq(grid.origins[0].x, 0);
    rewind_work(NULL);
}

static Point crossing_grid(bool disagree) {
    enum { N = 960, PERIOD = 2 * PATCH };

    Sheet sheet = {.w = N, .h = N, .clip = {0, 0, N, N}, .transform = identity()};
    Image film = image(N, N);
    Frame frame = {.w = N / 2,
                   .h = N / 2,
                   .scale = {5, 5},
                   .detail = image(N, N),
                   .sheets = &film,
                   .camera = {.sheet = &sheet,
                              .n = 1,
                              .theta = .0001,
                              .span = {N / 8, N / 8},
                              .bounds = {-.5, -.5, N - .5, N - .5},
                              .camera = identity(),
                              .grid = new_grid(N / (2 * GAP) + 2, N / (2 * GAP) + 2, pt(0, 0), GAP)}};
    Grid g = frame.camera.grid;

    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) {
            int shift = disagree && (x / PERIOD + y / PERIOD) % 2 ? -1 : 1;
            int u = x % PERIOD - PATCH, v = y % PERIOD - PATCH;
            *at(frame.detail, x, y) = !u || !v ? 220 : 30;
            *at(film, x, y) = u == shift || v == shift ? 220 : 30;
        }

    Point *delta = temporary(area(g.w, g.h), sizeof(Point));

    refine_ridges(&frame, delta);
    Point d = delta[(g.h / 2) * g.w + g.w / 2];

    rewind_work(NULL);

    return d;
}

Test(registration, crossing_directions_must_agree_across_training_blocks) {
    Point d = crossing_grid(false);

    cr_assert_gt(d.x, 0.);
    cr_assert_gt(d.y, 0.);
    cr_assert_leq(length(d), ROAD_SIGMA);
    cr_assert_eq(length(crossing_grid(true)), 0.);
}

Test(registration, compressed_greys_use_training_contrast_without_inventing_texture) {
    Image a = image(8 * PATCH, 4 * PATCH), b = image(a.w, a.h), map = image(a.w, a.h);

    for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w; x++) {
            int level = x / PATCH;
            float value = 20.f + (float)level;
            *at(a, x, y) = value;
            *at(b, x, y) = reserved(level, y / PATCH) ? 225.f : value;
            *at(map, x, y) = 45.f + 12.f * (float)level;
        }

    *at(a, 0, 0) = 0;
    *at(a, 1, 0) = 1;
    *at(a, 2, 0) = 255;
    match_contrast(a, map, PATCH);
    match_contrast(b, map, PATCH);
    cr_assert_eq(*at(a, 0, 0), 0);
    cr_assert_eq(*at(a, 1, 0), 1);
    cr_assert_eq(*at(a, 2, 0), 255);
    cr_assert_gt(*at(a, 5 * PATCH, 0) - *at(a, 2 * PATCH, 0), 3.);

    for (int y = 0; y < a.h; y++)
        for (int x = 3; x < a.w; x++) {
            if (!reserved(x / PATCH, y / PATCH))
                cr_assert_eq(*at(a, x, y), *at(b, x, y));

            if (x > 3 && x % PATCH)
                cr_assert_eq(*at(a, x, y), *at(a, x - 1, y));
        }

    for (size_t i = 0; i < count_pixels(a); i++)
        a.p[i] = 40.f;

    match_contrast(a, map, PATCH);

    for (size_t i = 0; i < count_pixels(a); i++)
        cr_assert_eq(a.p[i], 40.f);

    rewind_work(NULL);
}

Test(registration, dark_exposure_requires_training_signal) {
    Image photo = image(4 * PATCH, 2 * PATCH);

    cr_assert_not(underexposed(photo));

    for (int y = 0; y < PATCH; y++)
        for (int x = 0; x < PATCH; x++)
            *at(photo, x, y) = 2;

    cr_assert_not(underexposed(photo));

    for (int y = 0; y < PATCH; y++)
        for (int x = 2 * PATCH; x < 3 * PATCH; x++)
            *at(photo, x, y) = 2;

    cr_assert(underexposed(photo));
    rewind_work(NULL);
}

// Both cameras see the same reserved dark block. Only the second exposure
// has evidence of quantized shadows outside the verification region.
Test(registration, shadow_contrast_requires_local_training_evidence) {
    enum { W = 288, H = 96 };

    Sheet sheet = {.w = W, .h = H, .clip = {0, 0, W, H}, .transform = identity()};
    Image film = image(W, H);
    Frame f = {.w = W / 2,
               .h = H / 2,
               .scale = {5, 5},
               .sheets = &film,
               .shadows = true,
               .rugged = true,
               .camera = {.sheet = &sheet,
                          .n = 1,
                          .theta = .0001,
                          .span = {36, 12},
                          .bounds = {-.5, -.5, W - .5, H - .5},
                          .camera = identity()}};

    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            *at(film, x, y) = x < 48 ? 2.f : x < 96 ? 0.f : 180.f;

    Image first = render(&f, 1., false);

    cr_assert_float_eq(*at(first, 12, 10), 2., .001);

    for (int y = 0; y < H; y++)
        for (int x = 112; x < 174; x++)
            *at(film, x, y) = 2.f;

    Image second = render(&f, 1., false);

    cr_assert_gt(*at(second, 12, 10), *at(first, 12, 10));
    cr_assert_lt(*at(second, 38, 10), .01f);
    cr_assert_lt(*at(second, 12, 10), *at(second, 120, 10));
    rewind_work(NULL);
}
