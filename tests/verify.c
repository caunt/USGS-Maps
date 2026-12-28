#include "road.h"
#include <criterion/criterion.h>
#include <gdal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { SIZE = 576, DETAIL = 4, LINES = 6, SHEET = SIZE * DETAIL };

typedef struct {
    Film *film;
    Sheet *sheet;
    Map map;
    Point bump;
    bool blank, cloud, unmapped, soft;
} Scan;

static bool on_road(int x, int y) {
    return abs(x % (SHEET / LINES) - 48 * DETAIL) <= 1 || abs(y % (SHEET / LINES) - 48 * DETAIL) <= 1;
}

// Rolling land south of the equator with a level lake in the east.
static void terrain(void) {
    enum { SAMPLES = 1201 };

    const double step = .18 / (SAMPLES - 1);
    double geo[6] = {-.02 - step / 2, step, 0, .02 + step / 2, 0, -step};

    for (int k = 0; k < 4; k++) {
        char path[96];

        snprintf(path, sizeof path, "data/elevation/Copernicus_DSM_COG_10_N%02d_00_E%03d_00_DEM.tif",
                 -(k / 2), -(k % 2));
        GDALDatasetH ds =
            GDALCreate(GDALGetDriverByName("GTiff"), path, SAMPLES, SAMPLES, 1, GDT_Float32, NULL);

        cr_assert_not_null(ds);
        GDALSetProjection(ds, "EPSG:4326");
        GDALSetGeoTransform(ds, geo);

        for (int y = 0; y < SAMPLES; y++) {
            float row[SAMPLES];

            for (int x = 0; x < SAMPLES; x++) {
                double lon = -.02 + x * step, lat = .02 - y * step;
                bool lake = lon > .097;

                row[x] = lake ? 7.f : (float)(100 + 20 * sin(700 * lon) + 15 * cos(900 * lat));
            }

            cr_assert_eq(GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, 0, y, SAMPLES, 1, row, SAMPLES,
                                      1, GDT_Float32, 0, 0),
                         CE_None);
        }

        GDALClose(ds);
    }
}

// A textured photograph with a net of bright roads, 2.5 m to the pixel.
// Cloud can hide its eastern end. A worn film is soft and faint, and only
// pixels of 40 m tell its detail from its grain.
static void photograph(const char *path, int clear, bool worn) {
    GDALDatasetH ds = GDALCreate(GDALGetDriverByName("GTiff"), path, SHEET, SHEET, 1, GDT_Byte, NULL);

    cr_assert_not_null(ds);
    void *mark = checkpoint();
    Image soft = image(SHEET, SHEET), film = image(SHEET, SHEET);
    unsigned state = 7;

    for (size_t i = 0; i < count_pixels(soft); i++) {
        state = 1664525U * state + 1013904223U;
        soft.p[i] = (float)(state >> 24);
    }

    gaussian(soft, soft, 4, 0, false);
    unsigned char *pixels = temporary(count_pixels(soft), 1);

    for (int y = 0; y < SHEET; y++)
        for (int x = 0; x < SHEET; x++) {
            double v = 80 + 8 * (*at(soft, x, y) - 127.5);
            *at(film, x, y) = x >= clear ? 230.f : on_road(x, y) ? 240.f : (float)clamp(v, 20, 150);
        }

    if (worn)
        gaussian(film, film, 18, 0, false);

    for (size_t i = 0; i < count_pixels(film); i++) {
        state = 1664525U * state + 1013904223U;
        double v = film.p[i], grain = (state >> 24) / 127.5 - 1;

        pixels[i] = (unsigned char)(worn ? 110 + .13 * (v - 80) + 2 * grain : v);
    }

    cr_assert_eq(GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, 0, 0, SHEET, SHEET, pixels, SHEET,
                              SHEET, GDT_Byte, 0, 0),
                 CE_None);
    GDALClose(ds);
    rewind_work(mark);
}

static void settlements(void) {
    const char *id[] = {"UA01", "UA02", "UA03"};
    char dir[] = "/tmp/verify-XXXXXX";

    cr_assert_not_null(mkdtemp(dir));
    cr_assert_eq(chdir(dir), 0);
    cr_assert_eq(mkdir("data", 0700), 0);
    cr_assert_eq(mkdir("data/elevation", 0700), 0);
    terrain();
    sqlite3 *db = database("data/places.sqlite", SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE);
    sqlite3_stmt *s = NULL;

    cr_assert_eq(sqlite3_exec(db, "CREATE TABLE places(id,k,level,lon,lat,wkb)", 0, 0, 0), SQLITE_OK);
    sqlite3_prepare_v2(db, "INSERT INTO places VALUES(?,'M',4,0,0,?)", -1, &s, NULL);
    GEOSContextHandle_t g = GEOS_init_r();

    app.nplaces = 3;
    app.place = allocate(3, sizeof(Place));

    // One settlement at each end of the photograph, and one outside that the
    // index of the film names all the same.
    for (int i = 0; i < 3; i++) {
        GEOSGeometry *town = GEOSGeom_createRectangle_r(g, 200 + 3600 * i, -5500, 2000 + 3600 * i, -200);
        size_t bytes = 0;
        unsigned char *wkb = GEOSGeomToWKB_buf_r(g, town, &bytes);

        cr_assert(copy_text(app.place[i].id, sizeof app.place[i].id, id[i]));
        app.place[i].en = strdup(id[i]);
        sqlite3_bind_text(s, 1, id[i], -1, SQLITE_STATIC);
        sqlite3_bind_blob(s, 2, wkb, (int)bytes, SQLITE_TRANSIENT);
        cr_assert_eq(sqlite3_step(s), SQLITE_DONE);
        sqlite3_reset(s);
        GEOSFree_r(g, wkb);
        GEOSGeom_destroy_r(g, town);
    }

    GEOS_finish_r(g);
    sqlite3_finalize(s);
    sqlite3_close(db);

    Json *index = json_tokener_parse("{\"places\": [\"UA01\", \"UA02\", \"UA03\"]}");

    cr_assert_eq(mkdir("store", 0700), 0);
    cr_assert_eq(mkdir("store/DS01-1", 0700), 0);
    cr_assert_eq(json_object_to_file("store/DS01-1/index.json", index), 0);
    json_object_put(index);
}

static RoadData *road_net(void) {
    enum { PIECES = 45 };

    RoadData *data = temporary(1, sizeof(RoadData));

    data->section = temporary(2 * LINES * PIECES, sizeof(Section));

    for (int k = 0; k < 2 * LINES * PIECES; k++) {
        Section *s = data->section + data->n++;
        int line = k / PIECES, vertical = line % 2;
        double across = (line / 2 + .5) * SIZE / LINES + .5 / DETAIL - .5,
               along = 20 + 12. * (k % PIECES);

        s->key = 5 * (line + 1);
        s->normal = vertical ? pt(1, 0) : pt(0, 1);
        s->center = vertical ? pt(across, along) : pt(along, across);

        for (int i = 0; i < SLICES; i++)
            s->path[i] = add(s->center, mul(pt(s->normal.y, s->normal.x), (i - 12) / 3.));
    }

    return data;
}

// The mapped net lies 4 m beside the roads of the reference picture, which
// does not show its last road at all.
Test(placement, lines_move_onto_the_roads_of_the_reference) {
    Frame f = {.film = &(Film){.id = "DS01-1"}, .w = SIZE, .h = SIZE};
    RoadData *net = road_net();
    Profile *views = temporary((size_t)net->n, sizeof(Profile));
    Point *before = temporary((size_t)net->n, sizeof(Point));
    double error = 0;
    int shown = 0;

    app.threads = 1;
    app.active = 1;

    for (int i = 0; i < net->n; i++) {
        bool empty = net->section[i].key == 10 * LINES;

        before[i] = net->section[i].center;

        for (int k = 0; k < WIDE_LANE; k++) {
            double x = (k - WIDE_LANE / 2 - 8) / 5., road = empty ? 0 : exp(-.5 * x * x);

            for (int j = 0; j < 3; j++)
                views[i].rows[j][k] = (float)(80 + 100 * road);

            if (abs(k - WIDE_LANE / 2) <= LANE / 2)
                views[i].line[k - (WIDE_LANE - LANE) / 2] = (float)(2 * road);
        }
    }

    move_lines(&f, net, views);

    for (int i = 0; i < net->n; i++) {
        const Section *s = net->section + i;

        cr_assert_eq(s->hidden, s->key == 10 * LINES);
        if (s->hidden)
            continue;

        shown++;
        error = fmax(error, fabs(10 * dot2(sub(s->center, before[i]), s->normal) - 4));
    }

    cr_assert_eq(shown, net->n * (2 * LINES - 1) / (2 * LINES));
    cr_assert_lt(error, 1);
    rewind_work(NULL);
}

// Verify two windows. Move the right half of the camera away from the map
// or leave one window without any reference to compare.
static void verify_scan(void *arg) {
    Scan *scan = arg;
    Frame f = {.film = scan->film,
               .w = SIZE,
               .h = SIZE,
               .scale = {10. / DETAIL, 10. / DETAIL},
               .camera = {.sheet = scan->sheet,
                          .n = 1,
                          .theta = .0001,
                          .span = {SIZE / 4, SIZE / 4},
                          .bounds = {-.5, -.5, SHEET - .5, SHEET - .5},
                          .axis = {{.025, 0, .125, 0, -.025, .125, 0, 0, 1}},
                          .camera = identity()}};

    frame_axes(&f);
    // The map shows the photograph where it belongs.
    Image map = render(&f, 1, false);

    Sheet worn = *scan->sheet;

    if (scan->soft) {
        cr_assert(copy_text(worn.path, sizeof worn.path, "/vsimem/worn.tif"));
        photograph(worn.path, SHEET, true);
        f.camera.sheet = &worn;
    }

    f.camera.grid = new_grid(SIZE / GAP + 2, SIZE / GAP + 2, pt(0, 0), GAP);

    for (int y = 0; y < f.camera.grid.h; y++)
        for (int x = 0; x < f.camera.grid.w; x++) {
            double ramp = clamp((x * GAP - SIZE / 2.) / 96, 0, 1);
            f.camera.grid.v[y * f.camera.grid.w + x] = mul(scan->bump, ramp);
        }

    for (int y = 30; y < SIZE; y += 100)
        for (int x = 30; x < SIZE; x += 100)
            add_match(&f.controls, pt(x, y), pt(0, 0));

    Frame *windows = temporary(2, sizeof(Frame));

    for (int i = 0; i < 2; i++) {
        windows[i] = f;
        windows[i].w = SIZE / 2;
        windows[i].origin = pt(SIZE / 2 * i, 0);
        windows[i].core = (Bounds){SIZE / 2 * i, 0, SIZE / 2 * (i + 1), SIZE};
        windows[i].reference = image(SIZE / 2, SIZE);

        for (int y = 0; y < SIZE && !(scan->blank && i); y++)
            memcpy(at(windows[i].reference, 0, y), at(map, SIZE / 2 * i, y), SIZE / 2 * sizeof(float));
    }

    Areas areas = {.n = 9, .centers = temporary(9, sizeof(Point))};

    for (int i = 0; i < 9; i++)
        areas.centers[i] = sensor(&f, pt((i % 3 + .5) * SIZE / 3, (i / 3 + .5) * SIZE / 3));

    RoadData *net = road_net();

    if (scan->unmapped)
        net->n = 0;

    scan->map.cells = areas.n;
    verify_map(&f, windows, 2, areas, &scan->map, net);
}

// Every area belongs to all three checks of both passes, whatever fails.
static void verify(Scan scan, const char *reason, const char *counts) {
    static Film film = {.id = "DS01-1"};
    static Sheet sheet = {.path = "/vsimem/scan.tif",
                          .w = SHEET,
                          .h = SHEET,
                          .clip = {0, 0, SHEET, SHEET},
                          .transform = {{1, 0, 0, 0, 1, 0, 0, 0, 1}}};

    GDALAllRegister();
    photograph(sheet.path, scan.cloud ? 5 * SHEET / 6 : SHEET, false);
    settlements();
    scan.film = &film;
    scan.sheet = &sheet;
    app.threads = 1;
    app.active = 1;
    bool passed = attempt(verify_scan, &scan);

    cr_assert_eq(passed, !reason, "%s", failure_reason());
    if (reason) {
        cr_assert_eq(strncmp(failure_reason(), reason, strlen(reason)), 0, "%s", failure_reason());
        cr_assert_not_null(strstr(failure_reason(), counts), "%s", failure_reason());
    }

    for (int i = 0; i < 6; i++)
        cr_assert_eq(scan.map.checks[i].cells, 9);

    cr_assert_eq(scan.map.nplaces, 2);
    free(scan.map.places);
    clear_catalog();
    VSIUnlink(sheet.path);
    VSIUnlink("/vsimem/worn.tif");
    GDALDestroyDriverManager();
}

Test(verification, accepts_an_aligned_film) {
    verify((Scan){0}, NULL, NULL);
}

Test(verification, a_displaced_area_rejects_the_film_after_every_check) {
    verify((Scan){.bump = {.8, 0}}, "image area median ", "/9, bad settlements 0/2");
}

Test(verification, a_displaced_settlement_leaves_no_area_unchecked) {
    verify((Scan){.bump = {.6, .6}}, "image area median ", "/9, bad settlements 1/2");
}

Test(verification, checks_the_other_window_when_one_has_no_matches) {
    verify((Scan){.blank = true}, "too few independent", "/9, bad settlements 0/2");
}

Test(verification, skips_only_the_areas_under_cloud) {
    verify((Scan){.cloud = true}, NULL, NULL);
}

Test(verification, cloud_does_not_excuse_the_ground_beside_it) {
    verify((Scan){.cloud = true, .bump = {.8, 0}}, "image area median ", "/9, bad settlements 0/2");
}

Test(verification, the_image_decides_where_no_roads_are_mapped) {
    verify((Scan){.unmapped = true}, NULL, NULL);
}

Test(verification, a_displaced_area_needs_no_roads_to_reject_the_film) {
    verify((Scan){.unmapped = true, .bump = {.8, 0}}, "image area median ", "/9, bad settlements 0/2");
}

Test(verification, soft_film_without_matches_accuses_nothing) {
    verify((Scan){.soft = true, .blank = true, .unmapped = true}, NULL, NULL);
}

enum { FIELD = 1440 };

typedef struct {
    Sheet *sheet;
    bool soft;
} Fields;

static void look(void *arg) {
    const Fields *fields = arg;
    Sheet *sheet = fields->sheet;
    Frame f = {.w = FIELD,
               .h = FIELD / 2,
               .scale = {10, 10},
               .camera = {.sheet = sheet,
                          .n = 1,
                          .theta = .0001,
                          .span = {FIELD / 4, FIELD / 8 - 12},
                          .bounds = {-.5, -.5, FIELD - .5, FIELD / 2 - 48.5},
                          .axis = {{.025, 0, .125, 0, -.025, .125, 0, 0, 1}},
                          .camera = identity()}};

    frame_axes(&f);
    Image coarse, ground = visible_ground(&f, &coarse);

    cr_assert_eq(ground.w, FIELD / PATCH);

    for (int y = 1; y < ground.h - 3; y++)
        for (int x = 1; x < ground.w - 1; x++) {
            int kind = x * 4 / ground.w;

            // Stay clear of the borders between the four fields.
            if (abs(x * 4 % ground.w - ground.w / 2) > ground.w / 2 - 20)
                continue;

            cr_expect_eq(*at(ground, x, y), kind == 0 && !fields->soft ? 1.f : 0.f, "field %d at %d,%d",
                         kind, x, y);
            cr_expect_eq(*at(coarse, x, y), kind == 0 ? 1.f : 0.f, "coarse field %d at %d,%d", kind, x,
                         y);
        }

    // Rows beyond the gate are not part of the exposure.
    cr_assert_eq(*at(ground, 2, ground.h - 1), -1.f);
}

// From west to east: land, film grain, solid cloud and a textured lake. On
// soft film the detail of the land is wider and fainter than the grain.
static void see_fields(bool worn) {
    Sheet sheet = {.path = "/vsimem/field.tif",
                   .w = FIELD,
                   .h = FIELD / 2,
                   .clip = {0, 0, FIELD, FIELD / 2},
                   .transform = {{1, 0, 0, 0, 1, 0, 0, 0, 1}}};
    char dir[] = "/tmp/ground-XXXXXX";

    GDALAllRegister();
    cr_assert_not_null(mkdtemp(dir));
    cr_assert_eq(chdir(dir), 0);
    cr_assert_eq(mkdir("data", 0700), 0);
    cr_assert_eq(mkdir("data/elevation", 0700), 0);
    terrain();
    unsigned state = 7;
    Image grain = image(sheet.w, sheet.h), soft = image(sheet.w, sheet.h);

    for (size_t i = 0; i < count_pixels(grain); i++) {
        state = 1664525U * state + 1013904223U;
        grain.p[i] = (float)(state >> 24) - 127.5f;
    }

    gaussian(grain, soft, worn ? 6 : 1.5, 0, false);
    GDALDatasetH ds =
        GDALCreate(GDALGetDriverByName("GTiff"), sheet.path, sheet.w, sheet.h, 1, GDT_Byte, NULL);

    cr_assert_not_null(ds);

    for (int y = 0; y < sheet.h; y++) {
        unsigned char row[FIELD];

        for (int x = 0; x < sheet.w; x++) {
            int kind = x * 4 / sheet.w;
            float v = kind == 1   ? 100 + .1f * *at(grain, x, y)
                      : kind == 2 ? 230
                                  : 100 + (worn ? 1.5f : .5f) * *at(soft, x, y);

            // Grain of its own, not the one that makes the land.
            if (worn && kind == 0)
                v += .2f * *at(grain, sheet.w - 1 - x, sheet.h - 1 - y);

            row[x] = (unsigned char)lrintf(v);
        }

        cr_assert_eq(GDALRasterIO(GDALGetRasterBand(ds, 1), GF_Write, 0, y, sheet.w, 1, row, sheet.w, 1,
                                  GDT_Byte, 0, 0),
                     CE_None);
    }

    GDALClose(ds);
    rewind_work(NULL);
    cr_assert(attempt(look, &(Fields){&sheet, worn}), "%s", failure_reason());
    VSIUnlink(sheet.path);
    GDALDestroyDriverManager();
}

Test(ground, only_shared_detail_over_land_is_ground) {
    see_fields(false);
}

Test(ground, soft_film_shows_its_land_in_wider_pixels) {
    see_fields(true);
}

// The strip has put this window in place, and only its west shows ground.
typedef struct {
    Frame frame;
    Image film, map;
    Point shift;
    int shown;
    bool other; // The film shows other ground than the map.
} Window;

static void follow(void *arg) {
    Window *w = arg;
    const Matches *found = &w->frame.controls;
    const Grid *g = &w->frame.camera.grid;

    coarse(&w->frame, w->film, w->map, false);

    if (w->other)
        cr_assert_eq(found->n, 0);
    else
        cr_assert_geq(found->n, 15);

    // The search window of a landmark can reach over the edge.
    for (int i = 0; i < found->n; i++)
        cr_assert_lt(found->a[i].p.x, w->shown + 2 * PATCH);

    // East of the ground nothing holds a curve of the window.
    for (int i = 0; i < g->w * g->h; i++)
        cr_assert_lt(length(sub(g->v[i], w->shift)), .1);
}

Test(ground, landmarks_on_a_part_of_a_window_stay_controls_but_do_not_move_it) {
    enum { W = 2880, H = 1440, SHOWN = W / 3 };

    const Point shift = {4, -6};
    char dir[] = "/tmp/window-XXXXXX";

    GDALAllRegister();
    cr_assert_not_null(mkdtemp(dir));
    cr_assert_eq(chdir(dir), 0);
    cr_assert_eq(mkdir("data", 0700), 0);
    cr_assert_eq(mkdir("data/elevation", 0700), 0);
    terrain();

    for (int other = 0; other < 2; other++) {
        Window w = {.frame = {.w = W,
                              .h = H,
                              .scale = {5, 5},
                              .panorama = true,
                              .ground = {{5, 0, 0, 0, -5, 0, 0, 0, 1}},
                              .camera.grid = new_grid(W / GAP + 2, H / GAP + 2, pt(0, 0), GAP)},
                    .film = image(W, H),
                    .map = image(W, H),
                    .shift = shift,
                    .shown = SHOWN,
                    .other = other};
        Image land[] = {image(W, H), image(W, H)};
        unsigned state = 7;

        for (int k = 0; k < 2; k++) {
            for (size_t i = 0; i < count_pixels(land[k]); i++) {
                state = 1664525U * state + 1013904223U;
                land[k].p[i] = (float)(state >> 24);
            }

            gaussian(land[k], land[k], 6, 0, false);
        }

        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int u = x - (int)shift.x, v = y - (int)shift.y;
                bool seen = x < SHOWN && u >= 0 && v >= 0 && v < H;

                *at(w.map, x, y) = *at(land[0], x, y);
                *at(w.film, x, y) = seen ? *at(land[other], u, v) : -1;
            }

        for (int y = 0; y < H; y += 8 * PATCH)
            for (int x = 0; x < W; x += 8 * PATCH)
                add_match(&w.frame.strip, pt(x, y), shift);

        cr_assert(attempt(follow, &w), "%s", failure_reason());
    }

    GDALDestroyDriverManager();
}
