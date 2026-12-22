#include "maps.h"
#include <curl/curl.h>
#include <errno.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char *text;
    size_t used;
} Response;

static size_t receive(void *ptr, size_t size, size_t count, void *arg) {
    Response *r = arg;
    size_t n = size * count;

    if (n > 4000000 - r->used)
        return 0;

    char *p = realloc(r->text, r->used + n + 1);

    if (!p)
        return 0;

    r->text = p;
    memcpy(p + r->used, ptr, n);
    r->used += n;
    p[r->used] = 0;

    return n;
}

// GLO-30 has regional coverage gaps. Only an explicit missing object
// in the worldwide GLO-90 collection identifies a sea-only tile.
bool ocean_tile(int north, int east) {
    static atomic_bool ocean[90][180];

    if (north < 0 || north >= 90 || east < 0 || east >= 180)
        return false;

    if (atomic_load(&ocean[north][east]))
        return true;

    char name[72], url[244], key[176];

    snprintf(name, sizeof name, "Copernicus_DSM_COG_30_N%02d_00_E%03d_00_DEM", north, east);
    snprintf(url, sizeof url, "https://copernicus-dem-90m.s3.amazonaws.com/%s/%s.tif", name, name);
    snprintf(key, sizeof key, "<Key>%s/%s.tif</Key>", name, name);
    CURL *curl = curl_easy_init();

    if (!curl)
        return false;

    Response r = {0};

    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_RANGE, "0-0");
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 12L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, receive);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &r);
    CURLcode result = curl_easy_perform(curl);
    long status = 0;

    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_easy_cleanup(curl);
    bool water = result == CURLE_OK && status == 404 && r.text &&
                 strstr(r.text, "<Code>NoSuchKey</Code>") && strstr(r.text, key);

    free(r.text);
    if (water)
        atomic_store(&ocean[north][east], true);

    return water;
}

static void delay(int seconds) {
    for (int i = 0; i < seconds && !atomic_load(&app.stop); i++)
        sleep(1);
}

static Json *request(CURL *curl, const char *method, const char *key, Json *body) {
    char url[192], header[2048];

    snprintf(url, sizeof url, "https://m2m.cr.usgs.gov/api/api/json/stable/%s", method);
    struct curl_slist *headers = curl_slist_append(NULL, "Content-Type: application/json");

    if (key) {
        snprintf(header, sizeof header, "X-Auth-Token: %s", key);
        headers = curl_slist_append(headers, header);
    }

    curl_easy_reset(curl);
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 120L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 20L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body ? json_object_to_json_string(body) : "{}");
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, receive);
    Json *result = NULL;

    for (int i = 0; i < 6 && !atomic_load(&app.stop); i++) {
        Response r = {0};

        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &r);
        CURLcode rc = curl_easy_perform(curl);
        long status = 0;

        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
        Json *doc = (rc == CURLE_OK && r.text && status == 200) ? json_tokener_parse(r.text) : NULL;

        free(r.text);
        if (!doc) {
            delay(1 << i);
            continue;
        }

        const char *error = string_field(doc, "errorCode");
        bool retry =
            strstr(error, "RATE") || strstr(error, "TEMPORAR") || strstr(error, "LIMIT_EXCEEDED");

        if (!*error)
            result = json_object_get(get(doc, "data"));

        json_object_put(doc);
        if (!retry)
            break;

        delay(10 + 5 * i);
    }

    curl_slist_free_all(headers);
    json_object_put(body);

    return result;
}

static Json *ticket(CURL *curl, const Film *f) {
    Json *login = json_object_new_object();

    json_object_object_add(login, "username", json_object_new_string(app.username));
    json_object_object_add(login, "token", json_object_new_string(app.token));
    Json *auth = request(curl, "login-token", NULL, login);

    if (!auth)
        return NULL;

    const char *key = json_object_get_string(auth);
    char label[116];

    snprintf(label, sizeof label, "ua-%s-%lld", f->id, (long long)time(NULL));
    Json *product = NULL;

    for (int i = 0; i <= 45 && !product && !atomic_load(&app.stop); i++) {
        Json *body = json_object_new_object();

        json_object_object_add(body, "label", json_object_new_string(label));
        if (!i) {
            Json *item = json_object_new_object(), *entries = json_object_new_array();

            json_object_object_add(item, "entityId", json_object_new_string(f->id));
            json_object_object_add(item, "productId", json_object_new_string(f->product));
            json_object_array_add(entries, item);
            json_object_object_add(body, "downloads", entries);
            json_object_object_add(body, "returnAvailable", json_object_new_boolean(1));
        }

        Json *info = request(curl, i ? "download-retrieve" : "download-request", key, body);

        if (!info)
            break;

        Json *list = get(info, i ? "available" : "availableDownloads");

        if (json_object_is_type(list, json_type_array)) {
            for (size_t j = 0; j < json_object_array_length(list); j++) {
                Json *entry = json_object_array_get_idx(list, j);

                if (!strcmp(f->id, string_field(entry, "entityId")) && *string_field(entry, "url")) {
                    product = json_object_get(entry);
                    break;
                }
            }
        }

        bool done =
            json_object_get_int(get(info, "numInvalidScenes")) > 0 || (i > 3 && !get(info, "requested"));

        json_object_put(info);
        if (done)
            break;

        if (!product && i)
            delay(imin(5 + i, 25));
    }

    json_object_put(request(curl, "logout", key, NULL));
    json_object_put(auth);

    return product;
}

typedef struct {
    Film *film;
    int fd;
    long status;
    int64_t offset, position, last;
    time_t tick;
    bool started, range, html;
} Transfer;

static size_t headers_in(char *ptr, size_t size, size_t count, void *closure) {
    Transfer *t = closure;
    size_t n = size * count;

    if (n >= 5 && !memcmp(ptr, "HTTP/", 5)) {
        char line[80] = {0};

        memcpy(line, ptr, n < 79 ? n : 79);
        char *space = strchr(line, ' ');

        t->status = space ? strtol(space + 1, NULL, 10) : 0;
        t->range = false;
        t->html = false;
    } else if (n > 15 && !strncasecmp(ptr, "Content-Range:", 14)) {
        char expected[80];
        int len =
            snprintf(expected, sizeof expected, "Content-Range: bytes %lld-", (long long)t->offset);

        t->range = len > 0 && n >= (size_t)len && !strncasecmp(ptr, expected, (size_t)len);
    } else if (n > 13 && !strncasecmp(ptr, "Content-Type:", 13))
        t->html = memmem(ptr, n, "html", 4) != NULL;

    return n;
}

static size_t write_chunk(void *buffer, size_t size, size_t count, void *closure) {
    Transfer *t = closure;
    size_t n = size * count;

    if (t->status >= 300 && t->status < 400)
        return n;

    if (atomic_load(&app.stop) || t->html || (t->status != 200 && !(t->status == 206 && t->range)))
        return 0;

    if (!t->started) {
        t->position = t->status == 206 ? t->offset : 0;
        if (ftruncate(t->fd, t->position) || lseek(t->fd, t->position, SEEK_SET) < 0)
            return 0;

        t->tick = time(NULL);
        t->last = t->position;
        t->started = true;
    }

    if ((int64_t)n > t->film->bytes - t->position)
        return 0;

    for (size_t offset = 0; offset < n;) {
        ssize_t written = write(t->fd, (char *)buffer + offset, n - offset);

        if (written < 0 && errno == EINTR)
            continue;

        if (written <= 0)
            return 0;

        offset += (size_t)written;
    }

    t->position += (int64_t)n;
    atomic_store(&t->film->received, t->position);
    time_t now = time(NULL);

    if (now - t->tick >= 3) {
        atomic_store(&t->film->rate, (t->position - t->last) / (now - t->tick));
        t->tick = now;
        t->last = t->position;
    }

    return n;
}

static bool approved_url(const char *url) {
    CURLU *part = curl_url();
    char *host = NULL;
    bool ok = part && !strncmp(url, "https://", 8) && !curl_url_set(part, CURLUPART_URL, url, 0) &&
              !curl_url_get(part, CURLUPART_HOST, &host, 0) && strlen(host) > 9 &&
              !strcasecmp(host + strlen(host) - 9, ".usgs.gov");

    curl_free(host);
    if (part)
        curl_url_cleanup(part);

    return ok;
}

bool file_hash(const char *path, const EVP_MD *hash, char hex[65]) {
    FILE *f = fopen(path, "rb");

    if (!f)
        return false;

    unsigned char *bytes = allocate(1024 * 1024, 1);
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    bool ok = ctx && EVP_DigestInit_ex(ctx, hash, NULL) == 1;

    while (ok) {
        size_t n = fread(bytes, 1, 1024 * 1024, f);

        if (n)
            ok = EVP_DigestUpdate(ctx, bytes, n) == 1;

        if (n < 1024 * 1024)
            break;
    }

    unsigned char output[EVP_MAX_MD_SIZE];
    unsigned int len = 0;

    ok = ok && !ferror(f) && EVP_DigestFinal_ex(ctx, output, &len) == 1 && len <= 32;
    if (ok)
        for (unsigned int j = 0; j < len; j++)
            snprintf(hex + 2 * j, 3, "%02x", output[j]);

    free(bytes);
    EVP_MD_CTX_free(ctx);
    fclose(f);

    return ok;
}

static bool fetch(Film *f, const char *dest) {
    char part[105], range[64];

    snprintf(part, sizeof part, "scratch/%s.part", f->id);
    Transfer t = {.film = f, .fd = open(part, O_RDWR | O_CREAT | O_NOFOLLOW, 0600)};

    if (t.fd < 0)
        return false;

    if (flock(t.fd, LOCK_EX | LOCK_NB)) {
        close(t.fd);

        return false;
    }

    t.offset = lseek(t.fd, 0, SEEK_END);
    if (t.offset < 0 || t.offset > f->bytes)
        t.offset = 0;

    atomic_store(&f->received, t.offset);
    CURL *curl = curl_easy_init();
    Json *offer = curl ? ticket(curl, f) : NULL;
    const char *url = string_field(offer, "url");
    bool ok = offer && approved_url(url);

    if (ok && t.offset < f->bytes) {
        curl_easy_reset(curl);
        curl_easy_setopt(curl, CURLOPT_URL, url);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 150L);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1L);
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "https");
        curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_chunk);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &t);
        curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, headers_in);
        curl_easy_setopt(curl, CURLOPT_HEADERDATA, &t);
        if (t.offset) {
            snprintf(range, sizeof range, "%lld-", (long long)t.offset);
            curl_easy_setopt(curl, CURLOPT_RANGE, range);
        }

        ok = curl_easy_perform(curl) == CURLE_OK && t.started && t.position == f->bytes;
    }

    if (ok)
        ok = fsync(t.fd) == 0;

    const char *sum = string_field(offer, "checksum");

    if (ok && (strlen(sum) == 32 || strlen(sum) == 64)) {
        char digest[65];

        ok = file_hash(part, strlen(sum) == 64 ? EVP_sha256() : EVP_md5(), digest) &&
             !strcasecmp(sum, digest);
        if (!ok && ftruncate(t.fd, 0) == 0)
            atomic_store(&f->received, 0);
    }

    json_object_put(offer);
    if (curl)
        curl_easy_cleanup(curl);

    if (ok)
        ok = rename(part, dest) == 0;

    close(t.fd);

    return ok;
}

bool download(Film *f) {
    char dest[105];

    snprintf(dest, sizeof dest, "scans/%s.archive", f->id);
    struct stat statbuf;

    if (stat(dest, &statbuf) || statbuf.st_size != f->bytes) {
        if (!app.token || !app.username) {
            log_line("USGS credentials needed for %s", f->id);

            return false;
        }

        struct statvfs space;

        if (statvfs(".", &space) ||
            (uint64_t)space.f_bavail * space.f_frsize < (uint64_t)f->bytes + 530000000000ULL) {
            log_line("Insufficient space for %s", f->id);

            return false;
        }

        bool ok = false;

        for (int i = 0; i < 3 && !ok && !atomic_load(&app.stop); i++)
            ok = fetch(f, dest);

        if (!ok)
            return false;
    }

    sqlite3 *db = database("data/films.sqlite", SQLITE_OPEN_READWRITE);

    if (!db)
        return false;

    sqlite3_stmt *s = NULL;
    bool ok =
        sqlite3_prepare_v2(db, "UPDATE films SET archived=1 WHERE id=?", -1, &s, NULL) == SQLITE_OK &&
        sqlite3_bind_text(s, 1, f->id, -1, SQLITE_STATIC) == SQLITE_OK &&
        sqlite3_step(s) == SQLITE_DONE && sqlite3_changes(db) == 1;

    sqlite3_finalize(s);
    sqlite3_close(db);
    if (ok)
        atomic_store(&f->archived, true);

    return ok;
}
