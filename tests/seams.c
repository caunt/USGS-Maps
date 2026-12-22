#include "vision.h"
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

    make_sheet(sheets, 0, HEIGHT);
    make_sheet(sheets + 1, OFFSET, HEIGHT);
    cr_assert(attempt(join, &camera), "%s", failure_reason());
    Point actual = project(sheets[1].transform, pt(OFFSET + 400, 800));

    cr_assert_lt(length(sub(actual, pt(400, 800))), .2);
    make_sheet(sheets + 1, OFFSET, HEIGHT / 6);
    cr_assert_not(attempt(join, &camera));
    cr_assert_str_eq(failure_reason(), "no verified overlap between sheets 0 and 1");
    VSIUnlink(sheets[0].path);
    VSIUnlink(sheets[1].path);
    GDALDestroyDriverManager();
}
