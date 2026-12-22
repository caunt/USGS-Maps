#include "maps.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Application app;

void log_line(const char *format, ...) {
    va_list args;

    va_start(args, format);
    flockfile(stderr);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    funlockfile(stderr);
    va_end(args);
}

void *allocate(size_t count, size_t size) {
    void *p = calloc(count ? count : 1, size);

    if (!p) {
        perror("allocation");
        abort();
    }

    return p;
}

bool copy_text(char *dst, size_t cap, const char *text) {
    if (!text || strlen(text) >= cap)
        return false;

    memcpy(dst, text, strlen(text) + 1);

    return true;
}

Json *get(Json *object, const char *name) {
    Json *value = NULL;

    if (object)
        json_object_object_get_ex(object, name, &value);

    return value;
}

const char *string_field(Json *obj, const char *key) {
    Json *v = get(obj, key);

    return json_object_is_type(v, json_type_string) ? json_object_get_string(v) : "";
}

bool valid_id(const char *value) {
    if (!value)
        return false;

    size_t count = strspn(value, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-");

    return count >= 5 && count < sizeof(app.film->id) && !value[count];
}

sqlite3 *database(const char *path, int flags) {
    sqlite3 *db = NULL;

    if (sqlite3_open_v2(path, &db, flags | SQLITE_OPEN_NOMUTEX, NULL) != SQLITE_OK) {
        log_line("%s: %s", path, sqlite3_errmsg(db));
        sqlite3_close(db);

        return NULL;
    }

    sqlite3_busy_timeout(db, 30000);

    return db;
}

static const char *column(sqlite3_stmt *statement, int index) {
    const char *value = (const char *)sqlite3_column_text(statement, index);

    return value ? value : "";
}

static bool read_films(void) {
    sqlite3 *db = database("data/films.sqlite", SQLITE_OPEN_READONLY);

    if (!db)
        return false;

    sqlite3_stmt *s = NULL;
    int status = sqlite3_prepare_v2(db,
                                    "SELECT id,day,dataset,label,mpp,product,bytes,coords,archived,"
                                    "count(*) OVER() FROM films ORDER BY bytes,id",
                                    -1, &s, NULL);

    if (status == SQLITE_OK)
        while ((status = sqlite3_step(s)) == SQLITE_ROW) {
            if (!app.film)
                app.film = allocate((size_t)sqlite3_column_int(s, 9), sizeof(Film));

            Film *f = app.film + app.nfilms++;
            f->bytes = sqlite3_column_int64(s, 6);
            if (!valid_id(column(s, 0)) || f->bytes <= 0 || f->bytes > INT64_MAX - app.total_bytes ||
                !copy_text(f->id, sizeof f->id, column(s, 0)) ||
                !copy_text(f->day, sizeof f->day, column(s, 1)) ||
                !copy_text(f->dataset, sizeof f->dataset, column(s, 2)) ||
                !copy_text(f->label, sizeof f->label, column(s, 3)) ||
                !copy_text(f->product, sizeof f->product, column(s, 5)))
                break;

            f->mpp = sqlite3_column_double(s, 4);
            f->coords = strdup(column(s, 7));
            if (!f->coords)
                break;

            atomic_init(&f->archived, sqlite3_column_int(s, 8) != 0);
            atomic_init(&f->map, NULL);
            atomic_init(&f->rate, 0);
            atomic_init(&f->received, 0);
            atomic_init(&f->downloading, false);
            app.total_bytes += f->bytes;
        }

    sqlite3_finalize(s);
    sqlite3_close(db);

    return status == SQLITE_DONE;
}

bool load_catalog(void) {
    if (!read_films())
        return false;

    sqlite3 *db = database("data/places.sqlite", SQLITE_OPEN_READONLY);

    if (!db)
        return false;

    sqlite3_stmt *s = NULL;
    int status = sqlite3_prepare_v2(
        db, "SELECT id,parent,lon,lat,en,area,count(*) OVER() FROM places ORDER BY id", -1, &s, NULL);

    if (status == SQLITE_OK)
        while ((status = sqlite3_step(s)) == SQLITE_ROW) {
            if (!app.place)
                app.place = allocate((size_t)sqlite3_column_int(s, 6), sizeof(Place));

            Place *p = app.place + app.nplaces++;
            if (!copy_text(p->id, sizeof p->id, column(s, 0)) ||
                !copy_text(p->parent, sizeof p->parent, column(s, 1)))
                break;

            p->lon = sqlite3_column_double(s, 2);
            p->lat = sqlite3_column_double(s, 3);
            p->en = strdup(column(s, 4));
            if (!p->en)
                break;

            p->area = sqlite3_column_double(s, 5);
            atomic_init(&p->count, 0);
            atomic_init(&p->visits, 0);
        }

    sqlite3_finalize(s);
    sqlite3_close(db);

    return status == SQLITE_DONE;
}

int place_index(const char *code) {
    int lo = 0, hi = app.nplaces;

    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        int cmp = strcmp(code, app.place[mid].id);

        if (!cmp)
            return mid;

        if (cmp < 0)
            hi = mid;
        else
            lo = mid + 1;
    }

    return -1;
}

const Location *coverage(const Map *m, int i) {
    if (!m)
        return NULL;

    int lo = 0, hi = m->nplaces;

    while (lo < hi) {
        int j = lo + (hi - lo) / 2;

        if (i == m->places[j].index)
            return m->places + j;

        if (i < m->places[j].index)
            hi = j;
        else
            lo = j + 1;
    }

    return NULL;
}

static int location_order(const void *a, const void *b) {
    const Location *x = a, *y = b;

    return (x->index > y->index) - (x->index < y->index);
}

bool publish(Film *film, Map *m) {
    if (!m || !m->nplaces || !m->cells || atomic_load(&film->map))
        return false;

    for (int i = 0; i < 6; i++) {
        const Scores *s = &m->checks[i];

        if (s->cells != m->cells || s->image_count < 30 || s->road_count < 30)
            return false;
    }

    qsort(m->places, (size_t)m->nplaces, sizeof(Location), location_order);

    for (int i = 0; i < m->nplaces; i++) {
        int k = m->places[i].index;

        if (k < 0 || k >= app.nplaces || (i && m->places[i - 1].index == k) ||
            !(m->places[i].cover > 0 && m->places[i].cover <= 1.000001))
            return false;
    }

    for (int i = 0; i < m->nplaces; i++) {
        int k = m->places[i].index;

        atomic_fetch_add(&app.place[k].visits, 1);

        for (int level = 0; k >= 0 && level < 8; level++) {
            atomic_fetch_add(&app.place[k].count, 1);
            k = place_index(app.place[k].parent);
        }
    }

    atomic_store(&film->map, m);
    atomic_fetch_add(&app.published, 1);

    return true;
}

void release_map(Map *m) {
    if (!m)
        return;

    free(m->camera.base.v);
    free(m->camera.grid.v);
    free(m->camera.sheet);
    free(m->places);
    free(m);
}

void clear_catalog(void) {
    for (int i = 0; i < app.nfilms; i++) {
        release_map(atomic_load(&app.film[i].map));
        free(app.film[i].coords);
    }

    for (int i = 0; i < app.nplaces; i++)
        free(app.place[i].en);

    free(app.film);
    free(app.place);
    app.film = NULL;
    app.place = NULL;
    app.nplaces = app.nfilms = 0;
    app.total_bytes = 0;
}
