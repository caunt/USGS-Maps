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

static void cache_pattern(TileCache *cache, int64_t key) {
    unsigned char data[BYTES];

    pattern(key, data);
    cache_tile(cache, key, data, BYTES);
}

// A tile is either cached completely or absent.
static bool cached(TileCache *cache, int64_t key) {
    unsigned char expected[BYTES], actual[BYTES];
    size_t n = read_cached_tile(cache, key, actual, BYTES);

    pattern(key, expected);
    cr_assert(n == 0 || (n == BYTES && !memcmp(actual, expected, BYTES)));

    return n != 0;
}

static void run(const char *sql) {
    sqlite3 *db = database(file, SQLITE_OPEN_READWRITE);

    cr_assert_eq(sqlite3_exec(db, sql, NULL, NULL, NULL), SQLITE_OK);
    sqlite3_close(db);
}

Test(disk_cache, keys_belong_to_one_source_and_position) {
    int last = (1 << 22) - 1;
    int64_t keys[] = {tile_key(WORLD_IMAGERY, 14, 8200, 5600), tile_key(SENTINEL, 14, 8200, 5600),
                      tile_key(WORLD_IMAGERY, 13, 8200, 5600), tile_key(WORLD_IMAGERY, 14, 5600, 8200),
                      tile_key(WORLD_IMAGERY, 22, last, last), tile_key(SENTINEL, 0, 0, 0)};
    TileCache cache;

    archive();
    open_tile_cache(&cache, file);

    for (int i = 0; i < 6; i++) {
        cr_assert_not(cached(&cache, keys[i]));
        cache_pattern(&cache, keys[i]);
    }

    close_tile_cache(&cache);
    open_tile_cache(&cache, file);

    for (int i = 0; i < 6; i++)
        cr_assert(cached(&cache, keys[i]));

    unsigned char small[BYTES - 1];

    cr_assert_eq(read_cached_tile(&cache, keys[0], small, sizeof small), 0);
    close_tile_cache(&cache);
}

Test(disk_cache, damaged_entries_are_replaced) {
    const char *damage[] = {"UPDATE tiles SET image=substr(image,1,6000)||zeroblob(6000)",
                            "UPDATE tiles SET image=substr(image,1,6000)", "UPDATE tiles SET image=NULL",
                            "UPDATE tiles SET digest=x'00'"};
    TileCache cache;

    archive();

    for (int i = 0; i < 4; i++) {
        open_tile_cache(&cache, file);
        cache_pattern(&cache, 7);
        cr_assert(cached(&cache, 7));
        run(damage[i]);
        cr_assert_not(cached(&cache, 7));
        cache_pattern(&cache, 7);
        cr_assert(cached(&cache, 7));
        close_tile_cache(&cache);
    }
}

Test(disk_cache, an_unusable_file_caches_nothing) {
    TileCache cache;

    archive();
    open_tile_cache(&cache, "missing/tiles.sqlite");
    cache_pattern(&cache, 1);
    cr_assert_not(cached(&cache, 1));
    close_tile_cache(&cache);
    FILE *out = fopen(file, "w");

    for (int i = 0; i < 5000; i++)
        fputs("not a database ", out);

    cr_assert_eq(fclose(out), 0);
    open_tile_cache(&cache, file);
    cache_pattern(&cache, 1);
    cr_assert_not(cached(&cache, 1));
    close_tile_cache(&cache);
}

Test(disk_cache, a_full_disk_leaves_the_cached_tiles_readable) {
    struct rlimit unlimited, full;
    TileCache cache;

    archive();
    open_tile_cache(&cache, file);
    signal(SIGXFSZ, SIG_IGN);
    cr_assert_eq(getrlimit(RLIMIT_FSIZE, &unlimited), 0);
    full = unlimited;
    full.rlim_cur = 200000;
    cr_assert_eq(setrlimit(RLIMIT_FSIZE, &full), 0);

    for (int i = 0; i < 50; i++)
        cache_pattern(&cache, i);

    cr_assert(cached(&cache, 0));
    cr_assert_not(cached(&cache, 49));
    cr_assert_eq(setrlimit(RLIMIT_FSIZE, &unlimited), 0);
    cache_pattern(&cache, 49);
    cr_assert(cached(&cache, 49));
    cr_assert(cached(&cache, 0));
    close_tile_cache(&cache);
}

static off_t log_size(void) {
    struct stat st;

    return stat("data/tiles.sqlite-wal", &st) ? 0 : st.st_size;
}

// Kill a process that is still writing after the given number of tiles.
static void kill_writer(int count, bool grow) {
    int ready[2];

    cr_assert_eq(pipe(ready), 0);
    pid_t child = fork();

    if (!child) {
        TileCache cache;

        open_tile_cache(&cache, file);
        if (grow)
            sqlite3_wal_autocheckpoint(cache.db, 0);

        for (int i = 0;; i++) {
            cache_pattern(&cache, i);
            if (i == count && write(ready[1], "", 1) != 1)
                _exit(1);
        }
    }

    char byte;

    cr_assert_eq(read(ready[0], &byte, 1), 1);
    kill(child, SIGKILL);
    cr_assert_eq(waitpid(child, NULL, 0), child);
}

static void check_file(int count) {
    TileCache cache;

    open_tile_cache(&cache, file);
    cr_assert_eq(log_size(), 0);

    for (int i = 0; i <= count; i++)
        cr_assert(cached(&cache, i));

    sqlite3_stmt *check = NULL;

    sqlite3_prepare_v2(cache.db, "PRAGMA integrity_check", -1, &check, NULL);
    cr_assert_eq(sqlite3_step(check), SQLITE_ROW);
    cr_assert_str_eq((const char *)sqlite3_column_text(check, 0), "ok");
    sqlite3_finalize(check);
    close_tile_cache(&cache);
}

Test(disk_cache, a_killed_writer_leaves_a_sound_file) {
    archive();
    kill_writer(700, false);
    check_file(700);
    // Enough tiles to empty the log several times.
    kill_writer(6000, false);
    check_file(6000);
}

Test(disk_cache, a_large_log_shrinks_at_the_next_start) {
    archive();
    kill_writer(4000, true);
    cr_assert_gt(log_size(), 40000000);
    check_file(4000);
}

Test(disk_cache, the_log_stays_small_while_all_threads_write) {
    off_t largest = 0;

    archive();
#pragma omp parallel num_threads(16) reduction(max : largest)
    {
        TileCache cache;

        open_tile_cache(&cache, file);

        for (int i = 0; i < 400; i++) {
            int key = omp_get_thread_num() * 400 + i;

            cache_pattern(&cache, key);
            cr_assert(cached(&cache, key));
            if (log_size() > largest)
                largest = log_size();
        }

#pragma omp barrier
        close_tile_cache(&cache);
    }
    cr_assert_lt(largest, 40000000);
    cr_assert_eq(log_size(), 0);
}

Test(disk_cache, threads_read_while_others_write) {
    enum { THREADS = 16, EACH = 40 };

    int missing = 0;

    archive();
#pragma omp parallel num_threads(THREADS) reduction(+ : missing)
    {
        TileCache cache;
        int id = omp_get_thread_num();

        open_tile_cache(&cache, file);

        for (int i = 0; i < EACH; i++) {
            cache_pattern(&cache, id * EACH + i);
            cached(&cache, (id * EACH + i * 37) % (THREADS * EACH));
        }

#pragma omp barrier

        for (int i = 0; i < THREADS * EACH; i++)
            missing += !cached(&cache, i);

        close_tile_cache(&cache);
    }
    cr_assert_eq(missing, 0);
}

static unsigned char shade(int x, int y) {
    return (unsigned char)(20 + (x / 3 + y / 5 + x / 256 * 7) % 200);
}

static void cached_map(void *unused) {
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

Test(disk_cache, supplies_the_reference_map_without_a_download) {
    TileCache cache;

    archive();
    open_tile_cache(&cache, file);

    for (int ty = 5598; ty < 5604; ty++)
        for (int tx = 8198; tx < 8204; tx++) {
            unsigned char pixels[256 * 256], encoded[100000];
            png_image image = {
                .version = PNG_IMAGE_VERSION, .width = 256, .height = 256, .format = PNG_FORMAT_GRAY};
            png_alloc_size_t n = sizeof encoded;

            for (int i = 0; i < 256 * 256; i++)
                pixels[i] = shade(tx * 256 + i % 256, ty * 256 + i / 256);

            cr_assert(png_image_write_to_memory(&image, encoded, &n, 0, pixels, 0, NULL));
            cache_tile(&cache, tile_key(WORLD_IMAGERY, 14, tx, ty), encoded, n);
        }

    close_tile_cache(&cache);
    app.threads = 4;
    app.active = 1;

    // Read from the disk cache, the memory cache, and the disk cache again.
    for (int i = 0; i < 3; i++) {
        cr_assert(attempt(cached_map, NULL), "%s", failure_reason());
        if (i)
            release_tile_caches();
    }
}
