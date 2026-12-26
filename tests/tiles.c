#include "vision.h"
#include <criterion/criterion.h>
#include <png.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

enum { BYTES = 12000 };

static const char *const file = "data/tiles.sqlite";

static void archive(void) {
    char dir[] = "/tmp/tiles-XXXXXX";

    cr_assert_not_null(mkdtemp(dir));
    cr_assert_eq(chdir(dir), 0);
    cr_assert_eq(mkdir("data", 0700), 0);
}

static void pattern(int64_t key, unsigned char data[BYTES]) {
    unsigned state = (unsigned)key;

    for (int i = 0; i < BYTES; i++) {
        state = 1664525U * state + 1013904223U;
        data[i] = (unsigned char)(state >> 24);
    }
}

static void put(TileStore *s, int64_t key) {
    unsigned char data[BYTES];

    pattern(key, data);
    save_tile(s, key, data, BYTES);
}

// A tile is either complete or absent.
static bool found(TileStore *s, int64_t key) {
    unsigned char expected[BYTES], actual[BYTES];
    size_t n = load_tile(s, key, actual, BYTES);

    pattern(key, expected);
    cr_assert(n == 0 || (n == BYTES && !memcmp(actual, expected, BYTES)));

    return n != 0;
}

static void run(const char *sql) {
    sqlite3 *db = database(file, SQLITE_OPEN_READWRITE);

    cr_assert_eq(sqlite3_exec(db, sql, NULL, NULL, NULL), SQLITE_OK);
    sqlite3_close(db);
}

Test(tiles, belong_to_one_source_and_position) {
    int last = (1 << 22) - 1;
    int64_t keys[] = {tile_key(WORLD_IMAGERY, 14, 8200, 5600), tile_key(SENTINEL, 14, 8200, 5600),
                      tile_key(WORLD_IMAGERY, 13, 8200, 5600), tile_key(WORLD_IMAGERY, 14, 5600, 8200),
                      tile_key(WORLD_IMAGERY, 22, last, last), tile_key(SENTINEL, 0, 0, 0)};
    TileStore s;

    archive();
    open_tiles(&s, file);

    for (int i = 0; i < 6; i++) {
        cr_assert_not(found(&s, keys[i]));
        put(&s, keys[i]);
    }

    close_tiles(&s);
    open_tiles(&s, file);

    for (int i = 0; i < 6; i++)
        cr_assert(found(&s, keys[i]));

    unsigned char small[BYTES - 1];

    cr_assert_eq(load_tile(&s, keys[0], small, sizeof small), 0);
    close_tiles(&s);
}

Test(tiles, damaged_entries_are_replaced) {
    const char *damage[] = {"UPDATE tiles SET image=substr(image,1,6000)||zeroblob(6000)",
                            "UPDATE tiles SET image=substr(image,1,6000)", "UPDATE tiles SET image=NULL",
                            "UPDATE tiles SET digest=x'00'"};
    TileStore s;

    archive();

    for (int i = 0; i < 4; i++) {
        open_tiles(&s, file);
        put(&s, 7);
        cr_assert(found(&s, 7));
        run(damage[i]);
        cr_assert_not(found(&s, 7));
        put(&s, 7);
        cr_assert(found(&s, 7));
        close_tiles(&s);
    }
}

Test(tiles, an_unusable_file_stores_nothing) {
    TileStore s;

    archive();
    open_tiles(&s, "missing/tiles.sqlite");
    put(&s, 1);
    cr_assert_not(found(&s, 1));
    close_tiles(&s);
    FILE *out = fopen(file, "w");

    for (int i = 0; i < 5000; i++)
        fputs("not a database ", out);

    cr_assert_eq(fclose(out), 0);
    open_tiles(&s, file);
    put(&s, 1);
    cr_assert_not(found(&s, 1));
    close_tiles(&s);
}

Test(tiles, a_full_disk_keeps_the_earlier_tiles) {
    struct rlimit unlimited, full;
    TileStore s;

    archive();
    open_tiles(&s, file);
    signal(SIGXFSZ, SIG_IGN);
    cr_assert_eq(getrlimit(RLIMIT_FSIZE, &unlimited), 0);
    full = unlimited;
    full.rlim_cur = 200000;
    cr_assert_eq(setrlimit(RLIMIT_FSIZE, &full), 0);

    for (int i = 0; i < 50; i++)
        put(&s, i);

    cr_assert(found(&s, 0));
    cr_assert_not(found(&s, 49));
    cr_assert_eq(setrlimit(RLIMIT_FSIZE, &unlimited), 0);
    put(&s, 49);
    cr_assert(found(&s, 49));
    cr_assert(found(&s, 0));
    close_tiles(&s);
}

Test(tiles, a_killed_writer_leaves_a_sound_file) {
    archive();
    int ready[2];

    cr_assert_eq(pipe(ready), 0);
    pid_t child = fork();

    if (!child) {
        TileStore s;

        open_tiles(&s, file);

        for (int i = 0;; i++) {
            put(&s, i);
            if (i == 700 && write(ready[1], "", 1) != 1)
                _exit(1);
        }
    }

    char byte;

    cr_assert_eq(read(ready[0], &byte, 1), 1);
    kill(child, SIGKILL);
    cr_assert_eq(waitpid(child, NULL, 0), child);
    TileStore s;

    open_tiles(&s, file);

    for (int i = 0; i <= 700; i++)
        cr_assert(found(&s, i));

    sqlite3_stmt *check = NULL;

    sqlite3_prepare_v2(s.db, "PRAGMA integrity_check", -1, &check, NULL);
    cr_assert_eq(sqlite3_step(check), SQLITE_ROW);
    cr_assert_str_eq((const char *)sqlite3_column_text(check, 0), "ok");
    sqlite3_finalize(check);
    close_tiles(&s);
}

Test(tiles, threads_read_while_others_write) {
    enum { THREADS = 16, EACH = 40 };

    int missing = 0;

    archive();
#pragma omp parallel num_threads(THREADS) reduction(+ : missing)
    {
        TileStore s;
        int id = omp_get_thread_num();

#pragma omp critical
        open_tiles(&s, file);

        for (int i = 0; i < EACH; i++) {
            put(&s, id * EACH + i);
            found(&s, (id * EACH + i * 37) % (THREADS * EACH));
        }

#pragma omp barrier

        for (int i = 0; i < THREADS * EACH; i++)
            missing += !found(&s, i);

        close_tiles(&s);
    }
    cr_assert_eq(missing, 0);
}

static unsigned char shade(int x, int y) {
    return (unsigned char)(20 + (x / 3 + y / 5 + x / 256 * 7) % 200);
}

static void stored_map(void *unused) {
    enum { SIDE_PX = 300, LEFT = 256 * 8200 + 200, TOP = 256 * 5600 + 130 };

    double m = 2 * WORLD / (256. * (1 << 14));
    Frame f = {.w = SIDE_PX,
               .h = SIDE_PX,
               .scale = {1, 1},
               .ground = {{m, 0, m * (LEFT + .5) - WORLD, 0, -m, WORLD - m * (TOP + .5), 0, 0, 1}}};
    Image map = esri(&f, 1);

    for (int y = 0; y < SIDE_PX; y++)
        for (int x = 0; x < SIDE_PX; x++)
            cr_assert_eq(*at(map, x, y), shade(LEFT + x, TOP + y), "%d,%d", x, y);
}

Test(tiles, supply_the_reference_map_without_a_download) {
    TileStore s;

    archive();
    open_tiles(&s, file);

    for (int ty = 5598; ty < 5604; ty++)
        for (int tx = 8198; tx < 8204; tx++) {
            unsigned char pixels[256 * 256], encoded[100000];
            png_image image = {
                .version = PNG_IMAGE_VERSION, .width = 256, .height = 256, .format = PNG_FORMAT_GRAY};
            png_alloc_size_t n = sizeof encoded;

            for (int i = 0; i < 256 * 256; i++)
                pixels[i] = shade(tx * 256 + i % 256, ty * 256 + i / 256);

            cr_assert(png_image_write_to_memory(&image, encoded, &n, 0, pixels, 0, NULL));
            save_tile(&s, tile_key(WORLD_IMAGERY, 14, tx, ty), encoded, n);
        }

    close_tiles(&s);
    app.threads = 4;
    app.active = 1;

    // Read from the file, from memory, and from the file again.
    for (int i = 0; i < 3; i++) {
        cr_assert(attempt(stored_map, NULL), "%s", failure_reason());
        if (i)
            clear_tiles();
    }
}
