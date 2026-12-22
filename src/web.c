#include "maps.h"
#include <errno.h>
#include <geos_c.h>
#include <inttypes.h>
#include <limits.h>
#include <microhttpd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include <wctype.h>

#define FIELD(obj, k, v) json_object_object_add((obj), (k), (v))
#define INT(obj, k, v) FIELD(obj, k, json_object_new_int64(v))
#define STR(obj, k, v) FIELD(obj, k, json_object_new_string(v))
#define COLUMNS "p.id,p.name,p.en,p.k,p.kind,p.level,p.src,p.parent,p.region,p.lon,p.lat"

static int settlements(void) {
    int n = 0;

    for (int i = 0; i < app.nplaces; i++)
        if (atomic_load(&app.place[i].visits))
            n++;

    return n;
}

Json *activity(void) {
    Json *out = json_object_new_object();
    int active = atomic_load(&app.active), downloading = atomic_load(&app.transfers);
    int done = 0, views = 0;
    int64_t bytes = 0, speed = 0;

    for (int i = 0; i < app.nfilms; i++) {
        Film *f = app.film + i;

        if (atomic_load(&f->archived)) {
            done++;
            bytes += f->bytes;
        } else
            bytes += atomic_load(&f->received);

        speed += atomic_load(&f->rate);
        const Map *m = atomic_load(&f->map);

        if (m)
            views += m->nplaces;
    }

    STR(out, "state", active || downloading ? "running" : "idle");
    INT(out, "total", app.nfilms);
    INT(out, "downloaded", done);
    INT(out, "bytes", bytes);
    INT(out, "totalBytes", app.total_bytes);
    INT(out, "bytesPerSecond", speed);
    INT(out, "downloading", downloading);
    INT(out, "aligning", active);
    INT(out, "published", atomic_load(&app.published));
    INT(out, "failed", atomic_load(&app.failed));
    INT(out, "settlements", settlements());
    INT(out, "validatedViews", views);

    return out;
}

static int by_area(const void *a, const void *b) {
    const Place *p = *(const Place *const *)a, *q = *(const Place *const *)b;

    if (p->area != q->area)
        return p->area > q->area ? -1 : 1;

    return strcmp(p->id, q->id);
}

static Json *pins(void) {
    const Place **list = allocate((size_t)app.nplaces, sizeof *list);
    int n = 0;

    for (int i = 0; i < app.nplaces; i++)
        if (atomic_load(&app.place[i].visits))
            list[n++] = app.place + i;

    qsort(list, (size_t)n, sizeof *list, by_area);
    Json *array = json_object_new_array();

    for (int i = 0; i < n; i++) {
        const Place *p = list[i];
        Json *entry = json_object_new_array();

        json_object_array_add(entry, json_object_new_string(p->id));
        json_object_array_add(entry, json_object_new_double(p->lat));
        json_object_array_add(entry, json_object_new_double(p->lon));
        json_object_array_add(entry, json_object_new_string(p->en));
        json_object_array_add(array, entry);
    }

    free(list);

    return array;
}

static Json *record(sqlite3_stmt *s, int count) {
    Json *row = json_object_new_object();

    for (int j = 0; j < count; j++) {
        const char *key = sqlite3_column_name(s, j);

        switch (sqlite3_column_type(s, j)) {
        case SQLITE_INTEGER:
            INT(row, key, sqlite3_column_int64(s, j));
            break;
        case SQLITE_FLOAT:
            FIELD(row, key, json_object_new_double(sqlite3_column_double(s, j)));
            break;
        case SQLITE_TEXT:
            STR(row, key, (const char *)sqlite3_column_text(s, j));
            break;
        default:
            FIELD(row, key, NULL);
        }
    }

    int p = place_index(string_field(row, "id"));

    INT(row, "count", p >= 0 ? atomic_load(&app.place[p].count) : 0);

    return row;
}

static Json *rows(sqlite3 *db, const char *sql, const char **args, int n, int limit) {
    sqlite3_stmt *s = NULL;

    if (sqlite3_prepare_v2(db, sql, -1, &s, NULL) != SQLITE_OK)
        return NULL;

    for (int j = 0; j < n; j++)
        sqlite3_bind_text(s, j + 1, args[j], -1, SQLITE_STATIC);

    Json *records = json_object_new_array();

    while (limit && sqlite3_step(s) == SQLITE_ROW) {
        int p = place_index((const char *)sqlite3_column_text(s, 0));

        if (p >= 0 && atomic_load(&app.place[p].count) > 0) {
            json_object_array_add(records, record(s, sqlite3_column_count(s)));
            limit--;
        }
    }

    sqlite3_finalize(s);

    return records;
}

static Json *search(sqlite3 *db, const char *text) {
    char words[4][512] = {{0}};
    int n = 0;
    size_t length_out = 0;
    mbstate_t in = {0}, out = {0};

    for (int i = 0; text && *text && i < 95 && n < 4; i++) {
        wchar_t c;
        size_t read_count = mbrtowc(&c, text, MB_CUR_MAX, &in);

        if (read_count == (size_t)-1 || read_count == (size_t)-2 || !read_count)
            break;

        text += read_count;
        if (!iswalnum(c)) {
            if (length_out) {
                n++;
                length_out = 0;
            }

            continue;
        }

        if (length_out + MB_CUR_MAX >= sizeof words[0])
            break;

        size_t len = wcrtomb(words[n] + length_out, (wchar_t)towlower(c), &out);

        if (len == (size_t)-1)
            break;

        length_out += len;
    }

    if (length_out)
        n++;

    if (n == 0)
        return json_object_new_array();

    char first[520], also[520], more[3][520];

    snprintf(first, sizeof first, "%s%%", words[0]);
    snprintf(also, sizeof also, "%% %s%%", words[0]);

    for (int j = 1; j < 4; j++) {
        const char *word = j < n ? words[j] : "";

        snprintf(more[j - 1], sizeof more[0], "%%%s%%", word);
    }

    const char *args[] = {first, also, more[0], more[1], more[2]};

    return rows(db,
                "SELECT " COLUMNS ",r.name oblast,a.name district FROM places p "
                "LEFT JOIN places r ON p.region=r.id LEFT JOIN places b ON p.parent=b.id LEFT JOIN "
                "places a ON b.parent=a.id "
                "WHERE (p.level=4 OR p.k='K') AND (p.search LIKE ?1 OR p.search LIKE ?2) "
                "AND p.search||' '||ifnull(a.search,'')||' '||ifnull(r.search,'') LIKE ?3 "
                "AND p.search||' '||ifnull(a.search,'')||' '||ifnull(r.search,'') LIKE ?4 "
                "AND p.search||' '||ifnull(a.search,'')||' '||ifnull(r.search,'') LIKE ?5 "
                "ORDER BY (p.search LIKE ?1) DESC, CASE p.k WHEN 'K' THEN 0 WHEN 'M' THEN 1 ELSE 2 "
                "END,p.area DESC",
                args, 5, 60);
}

static bool in_photo(const Camera *camera, Point world) {
    Point p = negative(camera, world);

    for (int i = 0; i < camera->n; i++) {
        const Sheet *sheet = camera->sheet + i;
        Point q = project(sheet->transform, p);
        Rect b = sheet->clip;

        if (q.x > b.left && q.x < b.right && q.y > b.top && q.y < b.bottom)
            return true;
    }

    return false;
}

static Json *focus_bounds(GEOSContextHandle_t geo, const GEOSGeometry *poly, const Camera *camera) {
    double x0, y0, x1, y1;

    if (!GEOSGeom_getExtent_r(geo, poly, &x0, &y0, &x1, &y1))
        return NULL;

    double bounds[4] = {x1, y1, x0, y0};
    const GEOSPreparedGeometry *shape = GEOSPrepare_r(geo, poly);

    if (!shape)
        return NULL;

    int hits = 0, inside = 0;

    for (int j = 0; j < 96; j++)
        for (int i = 0; i < 96; i++) {
            double x = x0 + i * (x1 - x0) / 95, y = y0 + j * (y1 - y0) / 95;
            if (GEOSPreparedContainsXY_r(geo, shape, x, y) != 1)
                continue;

            inside++;
            if (!in_photo(camera, pt(x, y)))
                continue;

            hits++;
            bounds[0] = fmin(bounds[0], x);
            bounds[1] = fmin(bounds[1], y);
            bounds[2] = fmax(bounds[2], x);
            bounds[3] = fmax(bounds[3], y);
        }

    GEOSPreparedGeom_destroy_r(geo, shape);
    if (hits < 4 || 2 * hits > inside)
        return NULL;

    Json *array = json_object_new_array();

    for (int i = 0; i < 4; i++)
        json_object_array_add(array, json_object_new_double(bounds[i]));

    return array;
}

static int chronological(const void *a, const void *b) {
    const Film *p = *(const Film *const *)a, *q = *(const Film *const *)b;
    int cmp = strcmp(p->day, q->day);

    return cmp ? cmp : strcmp(p->id, q->id);
}

static Json *timeline(int index, GEOSContextHandle_t geo, const GEOSGeometry *polygon) {
    const Film **list = allocate((size_t)app.nfilms, sizeof *list);
    int count = 0;

    for (int j = 0; j < app.nfilms; j++)
        if (coverage(atomic_load(&app.film[j].map), index))
            list[count++] = app.film + j;

    qsort(list, (size_t)count, sizeof *list, chronological);
    Json *array = json_object_new_array();

    for (int i = 0; i < count; i++) {
        const Film *f = list[i];
        const Map *m = atomic_load(&f->map);
        const Location *loc = coverage(m, index);

        if (!loc)
            continue;

        Json *row = json_object_new_object();

        STR(row, "id", f->id);
        STR(row, "day", f->day);
        STR(row, "label", f->label);
        STR(row, "dataset", f->dataset);
        STR(row, "coords", f->coords);
        FIELD(row, "mpp", f->mpp ? json_object_new_double(f->mpp) : NULL);
        FIELD(row, "cover", json_object_new_double(loc->cover));
        if (polygon && loc->cover < .5)
            FIELD(row, "focusBounds", focus_bounds(geo, polygon, &m->camera));

        json_object_array_add(array, row);
    }

    free(list);

    return array;
}

static Json *place_info(sqlite3 *db, const char *id) {
    int index = place_index(id);

    if (index < 0)
        return NULL;

    sqlite3_stmt *s = NULL;

    if (sqlite3_prepare_v2(db, "SELECT " COLUMNS ",p.wkb,p.bbox FROM places p WHERE id=?", -1, &s,
                           NULL) != SQLITE_OK)
        return NULL;

    sqlite3_bind_text(s, 1, id, -1, SQLITE_STATIC);
    if (sqlite3_step(s) != SQLITE_ROW) {
        sqlite3_finalize(s);

        return NULL;
    }

    Json *result = record(s, 11);
    const char *box = (const char *)sqlite3_column_text(s, 12);

    FIELD(result, "bbox", box ? json_tokener_parse(box) : NULL);
    GEOSContextHandle_t geo = GEOS_init_r();
    const unsigned char *wkb = sqlite3_column_blob(s, 11);
    GEOSGeometry *poly =
        wkb ? GEOSGeomFromWKB_buf_r(geo, wkb, (size_t)sqlite3_column_bytes(s, 11)) : NULL;

    sqlite3_finalize(s);
    double l, t, r, b;

    if (poly && GEOSGeom_getExtent_r(geo, poly, &l, &t, &r, &b)) {
        GEOSGeometry *small = GEOSTopologyPreserveSimplify_r(geo, poly, fmax(r - l, b - t) / 1100);
        GEOSGeoJSONWriter *writer = GEOSGeoJSONWriter_create_r(geo);
        char *shape = GEOSGeoJSONWriter_writeGeometry_r(geo, writer, small ? small : poly, 0);

        if (shape) {
            FIELD(result, "shape", json_tokener_parse(shape));
            GEOSFree_r(geo, shape);
        }

        GEOSGeoJSONWriter_destroy_r(geo, writer);
        if (small)
            GEOSGeom_destroy_r(geo, small);
    }

    FIELD(result, "children",
          rows(db, "SELECT " COLUMNS " FROM places p WHERE parent=? ORDER BY en", &id, 1, INT_MAX));
    FIELD(result, "films", timeline(index, geo, poly));
    if (poly)
        GEOSGeom_destroy_r(geo, poly);

    GEOS_finish_r(geo);

    return result;
}

static const char *param(struct MHD_Connection *conn, const char *key) {
    return MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, key);
}

static bool number(const char *text, int *value) {
    if (!text || !*text)
        return false;

    char *end = NULL;

    errno = 0;
    long n = strtol(text, &end, 10);

    if (*end || errno || n < 0 || n > INT_MAX)
        return false;

    *value = (int)n;

    return true;
}

static enum MHD_Result reply(struct MHD_Connection *conn, unsigned int code, const char *mime,
                             const void *data, size_t size, enum MHD_ResponseMemoryMode mode) {
    struct MHD_Response *r = MHD_create_response_from_buffer(size, (void *)data, mode);

    if (!r) {
        if (mode == MHD_RESPMEM_MUST_FREE)
            free((void *)data);

        return MHD_NO;
    }

    MHD_add_response_header(r, "Content-Type", mime);
    MHD_add_response_header(r, "Cache-Control", "no-store");
    MHD_add_response_header(r, "X-Content-Type-Options", "nosniff");
    MHD_add_response_header(
        r, "Content-Security-Policy",
        "default-src 'self'; img-src 'self' blob: data: https://server.arcgisonline.com "
        "https://tiles.maps.eox.at; script-src "
        "'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'");
    enum MHD_Result ok = MHD_queue_response(conn, code, r);

    MHD_destroy_response(r);

    return ok;
}

static enum MHD_Result error_reply(struct MHD_Connection *c, unsigned int code) {
    return reply(c, code, "application/json", "{}", 2, MHD_RESPMEM_PERSISTENT);
}

static enum MHD_Result tile_request(struct MHD_Connection *conn, const char *path) {
    char id[56];
    const char *delimiter = strchr(path, '/');

    if (!delimiter || strcmp(delimiter, "/tile") || (size_t)(delimiter - path) >= sizeof id)
        return error_reply(conn, 404);

    memcpy(id, path, (size_t)(delimiter - path));
    id[delimiter - path] = 0;
    const char *place = param(conn, "place");
    int idx = place ? place_index(place) : -1;
    int z = 0, x = 0, y = 0;

    if (!number(param(conn, "z"), &z) || !number(param(conn, "x"), &x) ||
        !number(param(conn, "y"), &y) || z > 22 || x >= (1 << z) || y >= (1 << z))
        return error_reply(conn, 400);

    if (idx >= 0)
        for (int j = 0; j < app.nfilms; j++) {
            if (strcmp(app.film[j].id, id))
                continue;

            const Map *m = atomic_load(&app.film[j].map);
            if (!coverage(m, idx))
                break;

            size_t bytes = 0;
            unsigned char *png = map_tile(&m->camera, z, x, y, &bytes);
            if (!png)
                return error_reply(conn, 503);

            return reply(conn, 200, "image/png", png, bytes, MHD_RESPMEM_MUST_FREE);
        }

    return error_reply(conn, 404);
}

#define STATIC_FILE(file, mime)                                                                         \
    do {                                                                                                \
        extern const unsigned char _binary_web_##file##_start[], _binary_web_##file##_end[];            \
        return reply(conn, 200, mime, _binary_web_##file##_start,                                       \
                     (size_t)(_binary_web_##file##_end - _binary_web_##file##_start),                   \
                     MHD_RESPMEM_PERSISTENT);                                                           \
    } while (0)

static enum MHD_Result handle(void *cls, struct MHD_Connection *conn, const char *path,
                              const char *method, const char *version, const char *upload,
                              size_t *upload_size, void **context) {
    if (strcmp(method, "GET") && strcmp(method, "HEAD"))
        return error_reply(conn, 405);

    if (!strcmp(path, "/") || !strncmp(path, "/place/", 7) || !strncmp(path, "/region/", 8) ||
        !strncmp(path, "/oblast/", 8))
        STATIC_FILE(index_html, "text/html; charset=utf-8");

    if (!strcmp(path, "/leaflet.js"))
        STATIC_FILE(leaflet_leaflet_js, "text/javascript");

    if (!strcmp(path, "/leaflet.css"))
        STATIC_FILE(leaflet_leaflet_css, "text/css");

    if (!strcmp(path, "/leaflet.LICENSE"))
        STATIC_FILE(leaflet_LICENSE, "text/plain");

    if (!strncmp(path, "/api/image/", 11))
        return tile_request(conn, path + 11);

    Json *doc = NULL;
    if (!strcmp(path, "/api/activity"))
        doc = activity();
    else if (!strcmp(path, "/api/pins"))
        doc = pins();
    else if (!strcmp(path, "/api/generation")) {
        char generation[64];

        snprintf(generation, sizeof generation, "%" PRId64 "-%d", app.started,
                 atomic_load(&app.published));
        doc = json_object_new_object();
        STR(doc, "id", generation);
    } else {
        sqlite3 *db = database("data/places.sqlite", SQLITE_OPEN_READONLY);
        if (!db)
            return error_reply(conn, 503);

        if (!strcmp(path, "/api/directory")) {
            doc = json_object_new_object();
            FIELD(doc, "rows",
                  rows(db, "SELECT " COLUMNS " FROM places p WHERE level=1 ORDER BY en", NULL, 0,
                       INT_MAX));
            INT(doc, "viewable", settlements());
        } else if (!strcmp(path, "/api/search"))
            doc = search(db, param(conn, "q"));
        else if (!strncmp(path, "/api/place/", 11))
            doc = place_info(db, path + 11);
        else if (!strncmp(path, "/api/region/", 12))
            doc = place_info(db, path + 12);

        sqlite3_close(db);
    }

    if (!doc)
        return error_reply(conn, 404);

    const char *text = json_object_to_json_string_ext(doc, JSON_C_TO_STRING_PLAIN);
    enum MHD_Result ok =
        reply(conn, 200, "application/json; charset=utf-8", text, strlen(text), MHD_RESPMEM_MUST_COPY);

    json_object_put(doc);

    return ok;
}

void *serve(void) {
    return MHD_start_daemon(MHD_USE_INTERNAL_POLLING_THREAD | MHD_USE_EPOLL, (uint16_t)app.port, NULL,
                            NULL, handle, NULL, MHD_OPTION_THREAD_POOL_SIZE, 6u,
                            MHD_OPTION_CONNECTION_LIMIT, 160u, MHD_OPTION_CONNECTION_TIMEOUT, 30u,
                            MHD_OPTION_END);
}

void stop_serving(void *server) {
    MHD_stop_daemon(server);
}
