#include "vision.h"
#include <openssl/evp.h>
#include <string.h>

enum { DIGEST = 32 };

static bool checksum(const void *data, size_t size, unsigned char digest[DIGEST]) {
    return EVP_Digest(data, size, digest, NULL, EVP_sha256(), NULL) == 1;
}

// Any failure leaves the store without statements, and the caller uses the
// network. The write-ahead log lets all threads read during a write and
// drops an unfinished one after a crash. It has no need to sync each tile.
void open_tiles(TileStore *s, const char *path) {
    *s = (TileStore){.db = database(path, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE)};
    if (!s->db)
        return;

    sqlite3_busy_timeout(s->db, 2000);
    sqlite3_exec(s->db,
                 "PRAGMA journal_mode=WAL;PRAGMA synchronous=NORMAL;"
                 "CREATE TABLE IF NOT EXISTS tiles(key INTEGER PRIMARY KEY,digest BLOB,image BLOB)",
                 NULL, NULL, NULL);
    if (sqlite3_prepare_v2(s->db, "SELECT digest,image FROM tiles WHERE key=?", -1, &s->find, NULL) ||
        sqlite3_prepare_v2(s->db, "INSERT OR REPLACE INTO tiles VALUES(?,?,?)", -1, &s->keep, NULL)) {
        log_line("%s: %s", path, sqlite3_errmsg(s->db));
        close_tiles(s);
    }
}

void close_tiles(TileStore *s) {
    sqlite3_finalize(s->find);
    sqlite3_finalize(s->keep);
    sqlite3_close(s->db);
    *s = (TileStore){0};
}

// A damaged image can still decode into wrong pixels. Compare its checksum.
size_t load_tile(TileStore *s, int64_t key, unsigned char *data, size_t capacity) {
    if (!s->find)
        return 0;

    unsigned char digest[DIGEST];
    size_t size = 0;

    sqlite3_bind_int64(s->find, 1, key);
    if (sqlite3_step(s->find) == SQLITE_ROW) {
        const void *expected = sqlite3_column_blob(s->find, 0), *image = sqlite3_column_blob(s->find, 1);
        size_t n = (size_t)sqlite3_column_bytes(s->find, 1);

        if (expected && image && n <= capacity && sqlite3_column_bytes(s->find, 0) == DIGEST &&
            checksum(image, n, digest) && !memcmp(digest, expected, DIGEST)) {
            memcpy(data, image, n);
            size = n;
        }
    }

    sqlite3_reset(s->find);

    return size;
}

// Storing is optional. A full or read-only disk only costs a later download.
void save_tile(TileStore *s, int64_t key, const unsigned char *data, size_t size) {
    unsigned char digest[DIGEST];

    if (!s->keep || !checksum(data, size, digest))
        return;

    sqlite3_bind_int64(s->keep, 1, key);
    sqlite3_bind_blob(s->keep, 2, digest, DIGEST, SQLITE_STATIC);
    sqlite3_bind_blob(s->keep, 3, data, (int)size, SQLITE_STATIC);
    sqlite3_step(s->keep);
    sqlite3_reset(s->keep);
    sqlite3_clear_bindings(s->keep);
}
