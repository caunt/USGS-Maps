#include "vision.h"
#include <openssl/evp.h>
#include <pthread.h>
#include <string.h>

enum { DIGEST = 32, LOG_PAGES = 8192 };

static pthread_mutex_t writing = PTHREAD_MUTEX_INITIALIZER;

static bool checksum(const void *data, size_t size, unsigned char digest[DIGEST]) {
    return EVP_Digest(data, size, digest, NULL, EVP_sha256(), NULL) == 1;
}

// SQLite's own checkpoints do not wait for other writers. On a slow disk the
// log then always gains pages before it is copied, and grows without end.
// Empty it at 32 MB instead, while the calling thread is the only writer.
static int empty_log(void *unused, sqlite3 *db, const char *name, int pages) {
    if (pages >= LOG_PAGES)
        sqlite3_wal_checkpoint_v2(db, name, SQLITE_CHECKPOINT_TRUNCATE, NULL, NULL);

    return SQLITE_OK;
}

// Cache map tiles on disk. Any failure leaves the cache without statements,
// and the caller uses the network. The write-ahead log lets all threads read
// during a write and drops an unfinished one after a crash. It has no need
// to sync each tile.
void open_tile_cache(TileCache *cache, const char *path) {
    *cache = (TileCache){.db = database(path, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE)};
    if (!cache->db)
        return;

    pthread_mutex_lock(&writing);
    sqlite3_busy_timeout(cache->db, 2000);
    sqlite3_exec(cache->db,
                 "PRAGMA journal_mode=WAL;PRAGMA synchronous=NORMAL;"
                 "CREATE TABLE IF NOT EXISTS tiles(key INTEGER PRIMARY KEY,digest BLOB,image BLOB)",
                 NULL, NULL, NULL);
    // A killed process can leave a log behind.
    empty_log(NULL, cache->db, NULL, LOG_PAGES);
    sqlite3_wal_hook(cache->db, empty_log, NULL);
    pthread_mutex_unlock(&writing);
    if (sqlite3_prepare_v2(cache->db, "SELECT digest,image FROM tiles WHERE key=?", -1, &cache->find,
                           NULL) ||
        sqlite3_prepare_v2(cache->db, "INSERT OR REPLACE INTO tiles VALUES(?,?,?)", -1, &cache->insert,
                           NULL)) {
        log_line("Cannot cache map tiles in %s: %s", path, sqlite3_errmsg(cache->db));
        close_tile_cache(cache);
    }
}

void close_tile_cache(TileCache *cache) {
    sqlite3_finalize(cache->find);
    sqlite3_finalize(cache->insert);
    // The last connection removes the log. Close them one after the other, so
    // that one of them is the last.
    pthread_mutex_lock(&writing);
    sqlite3_close(cache->db);
    pthread_mutex_unlock(&writing);
    *cache = (TileCache){0};
}

// A damaged cached image can still decode into wrong pixels. Compare its
// checksum.
size_t read_cached_tile(TileCache *cache, int64_t key, unsigned char *data, size_t capacity) {
    if (!cache->find)
        return 0;

    unsigned char digest[DIGEST];
    size_t size = 0;

    sqlite3_bind_int64(cache->find, 1, key);
    if (sqlite3_step(cache->find) == SQLITE_ROW) {
        const void *expected = sqlite3_column_blob(cache->find, 0),
                   *image = sqlite3_column_blob(cache->find, 1);
        size_t n = (size_t)sqlite3_column_bytes(cache->find, 1);

        if (expected && image && n <= capacity && sqlite3_column_bytes(cache->find, 0) == DIGEST &&
            checksum(image, n, digest) && !memcmp(digest, expected, DIGEST)) {
            memcpy(data, image, n);
            size = n;
        }
    }

    sqlite3_reset(cache->find);

    return size;
}

// Caching is optional. A full or read-only disk only costs a later download.
void cache_tile(TileCache *cache, int64_t key, const unsigned char *data, size_t size) {
    unsigned char digest[DIGEST];

    if (!cache->insert || !checksum(data, size, digest))
        return;

    sqlite3_bind_int64(cache->insert, 1, key);
    sqlite3_bind_blob(cache->insert, 2, digest, DIGEST, SQLITE_STATIC);
    sqlite3_bind_blob(cache->insert, 3, data, (int)size, SQLITE_STATIC);
    pthread_mutex_lock(&writing);
    sqlite3_step(cache->insert);
    sqlite3_reset(cache->insert);
    pthread_mutex_unlock(&writing);
    sqlite3_clear_bindings(cache->insert);
}
