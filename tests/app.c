#include "maps.h"
#include <cpl_vsi.h>
#include <criterion/criterion.h>
#include <gdal.h>
#include <png.h>
#include <stdlib.h>

Test(catalog, rejects_unsafe_filenames) {
    cr_assert(valid_id("DS0123-4567AB001"));
    cr_assert_not(valid_id("../other"));
    cr_assert_not(valid_id("abc"));
    cr_assert_not(valid_id("AAA/BBB"));
}

Test(map, publishes_only_a_complete_scan) {
    app.nfilms = 1;
    app.nplaces = 1;
    app.film = allocate(1, sizeof(Film));
    app.place = allocate(1, sizeof(Place));
    cr_assert(copy_text(app.place[0].id, sizeof app.place[0].id, "UA00000000000000000"));
    Map *m = allocate(1, sizeof(Map));

    m->cells = 12;
    m->nplaces = 1;
    m->places = allocate(1, sizeof(Location));
    m->places[0] = (Location){0, 1};

    for (int i = 0; i < 6; i++) {
        m->checks[i] = (Scores){.cells = 12, .image_count = 75, .road_count = 50};
    }

    m->checks[5].cells--;
    cr_assert_not(publish(app.film, m));
    cr_assert_eq(atomic_load(&app.published), 0);
    cr_assert_null(atomic_load(&app.film->map));
    m->checks[5].cells++;
    cr_assert(publish(app.film, m));
    cr_assert_not(publish(app.film, m));
    Json *state = activity();

    cr_assert_eq(json_object_get_int(get(state, "published")), 1);
    cr_assert_eq(json_object_get_int(get(state, "settlements")), 1);
    json_object_put(state);
    clear_catalog();
}

Test(map, draws_a_real_tiff_into_a_png_tile) {
    GDALAllRegister();
    Sheet s = {.path = "/vsimem/input.tif",
               .w = TILE,
               .h = TILE,
               .clip = {0, 0, TILE, TILE},
               .transform = identity()};
    GDALDatasetH ds = GDALCreate(GDALGetDriverByName("GTiff"), s.path, TILE, TILE, 1, GDT_Byte, NULL);

    cr_assert_not_null(ds);
    CPLErr status = GDALFillRaster(GDALGetRasterBand(ds, 1), 123, 0);

    cr_assert_eq(status, CE_None);
    GDALClose(ds);
    double scale = 64. / WORLD;
    Camera c = {.axis = {{scale, 0, 64, 0, -scale, 64, 0, 0, 1}},
                .camera = identity(),
                .bounds = {0, 0, 512, 512},
                .theta = .0001,
                .span = {128, 128},
                .n = 1,
                .sheet = &s};
    size_t n = 0;
    unsigned char *data = map_tile(&c, 0, 0, 0, &n);

    cr_assert_not_null(data);
    png_image image = {.version = PNG_IMAGE_VERSION};

    cr_assert(png_image_begin_read_from_memory(&image, data, n));
    cr_assert_eq(image.width, TILE);
    cr_assert_eq(image.height, TILE);
    image.format = PNG_FORMAT_GA;
    unsigned char *decoded = allocate(PNG_IMAGE_SIZE(image), 1);

    cr_assert(png_image_finish_read(&image, NULL, decoded, 0, NULL));
    cr_assert_eq(decoded[(TILE * TILE / 2 + TILE / 2) * 2], 123);
    cr_assert_eq(decoded[(TILE * TILE / 2 + TILE / 2) * 2 + 1], 255);
    free(data);
    free(decoded);
    png_image_free(&image);
    VSIUnlink(s.path);
    GDALDestroyDriverManager();
}
