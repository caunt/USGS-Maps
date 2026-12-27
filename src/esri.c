#include "vision.h"
#include <curl/curl.h>
#include <jpeglib.h>
#include <png.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { TILE_PX = 256, BUCKETS = 8192, WAYS = 4, MAX_FETCHES = 16, MAX_BYTES = 1024 * 1024 };

typedef struct {
    uint64_t key, tick;
    unsigned char *gray;
} Tile;

typedef struct {
    pthread_mutex_t lock;
    Tile entries[WAYS];
    uint64_t tick;
} Bucket;

static Bucket memory_cache[BUCKETS];
static pthread_once_t initialized = PTHREAD_ONCE_INIT;

static void init_memory_cache(void) {
    for (int i = 0; i < BUCKETS; i++)
        pthread_mutex_init(&memory_cache[i].lock, NULL);
}

static pthread_mutex_t sentinel = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    struct jpeg_error_mgr base;
    jmp_buf error;
} JpegError;

static void jpeg_failed(j_common_ptr src) {
    JpegError *e = (JpegError *)src->err;

    longjmp(e->error, 1);
}

typedef struct {
    unsigned char *data;
    size_t used;
    bool intact; // Decoded without any warning.
} Bytes;

static bool decode(Bytes *b, unsigned char *gray) {
    b->intact = false;
    if (b->used < 8)
        return false;

    if (!png_sig_cmp(b->data, 0, 8)) {
        png_image p = {.version = PNG_IMAGE_VERSION};

        if (!png_image_begin_read_from_memory(&p, b->data, b->used))
            return false;

        p.format = PNG_FORMAT_GRAY;
        bool ok =
            p.width == TILE_PX && p.height == TILE_PX && png_image_finish_read(&p, NULL, gray, 0, NULL);

        png_image_free(&p);
        b->intact = ok;

        return ok;
    }

    struct jpeg_decompress_struct src = {0};
    JpegError error = {0};

    src.err = jpeg_std_error(&error.base);
    error.base.error_exit = jpeg_failed;
    if (setjmp(error.error)) {
        jpeg_destroy_decompress(&src);

        return false;
    }

    jpeg_create_decompress(&src);
    jpeg_mem_src(&src, b->data, b->used);
    jpeg_read_header(&src, TRUE);
    if (src.image_width != TILE_PX || src.image_height != TILE_PX) {
        jpeg_destroy_decompress(&src);

        return false;
    }

    src.out_color_space = JCS_GRAYSCALE;
    jpeg_start_decompress(&src);

    while (src.output_scanline < src.output_height) {
        JSAMPROW row = gray + src.output_scanline * TILE_PX;

        jpeg_read_scanlines(&src, &row, 1);
    }

    jpeg_finish_decompress(&src);
    b->intact = !error.base.num_warnings;
    jpeg_destroy_decompress(&src);

    return true;
}

static size_t receive(void *data, size_t size, size_t n, void *target) {
    Bytes *b = target;
    size_t count = size * n;

    if (count > MAX_BYTES - b->used)
        return 0;

    memcpy(b->data + b->used, data, count);
    b->used += count;

    return count;
}

static void blit(unsigned char *dst, int pitch, const unsigned char *pixels) {
    for (int i = 0; i < TILE_PX; i++)
        memcpy(dst + i * pitch, pixels + i * TILE_PX, TILE_PX);
}

// The server only offers HTTP/1.1, and a new connection takes as long as a
// request. Keep each connection open for the next region of the map.
struct Client {
    Client *next;
    CURL *curl;
    Bytes bytes;
    TileCache disk_cache;
};

static Client *idle;
static pthread_mutex_t clients = PTHREAD_MUTEX_INITIALIZER;

Client *take_client(void) {
    pthread_mutex_lock(&clients);
    Client *c = idle;
    CURL *curl = c ? NULL : curl_easy_init();

    if (c)
        idle = c->next;
    else if (curl) {
        c = allocate(1, sizeof *c);
        c->curl = curl;
        c->bytes.data = allocate(MAX_BYTES, 1);
        open_tile_cache(&c->disk_cache, "data/tiles.sqlite");
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 22L);
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 7L);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, receive);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &c->bytes);
        curl_easy_setopt(curl, CURLOPT_USERAGENT, "USGS-Maps/1");
    }

    pthread_mutex_unlock(&clients);

    return c;
}

void return_client(Client *c) {
    pthread_mutex_lock(&clients);
    c->next = idle;
    idle = c;
    pthread_mutex_unlock(&clients);
}

static bool unwanted(Wanted t) {
    return scan_stopped() || atomic_load(t.cancelled);
}

// Seconds to wait before a silent server is asked again, or -1 to give up.
// A server that asks for a longer wait than the time left is not asked again.
int retry_delay(int failures, int64_t requested, double elapsed) {
    enum { PATIENCE = 300, LONGEST = 60 };

    int left = (int)ceil(PATIENCE - elapsed);

    if (left <= 0 || requested > left)
        return -1;

    return requested > 0 ? (int)requested : imin(left, imin(LONGEST, 1 << imin(failures, 6)));
}

static bool starts_as_image(const Bytes *b) {
    return b->used >= 8 && (!png_sig_cmp(b->data, 0, 8) || (b->data[0] == 0xff && b->data[1] == 0xd8));
}

// A server that does not answer or refuses may be back in a few minutes. An
// error page is a refusal, whatever its status. A server that sends a broken
// image five times in a row has nothing else. Return 0 then.
long request_tile(Client *c, const char *url, Wanted t, unsigned char *gray) {
    enum { ATTEMPTS = 5, ERROR_PAGE = 1 };

    CURL *curl = c->curl;
    Bytes *data = &c->bytes;
    int broken = 0;

    curl_easy_setopt(curl, CURLOPT_URL, url);

    for (int i = 0; !unwanted(t); i++) {
        // Reopen a failed connection, retaining normal reuse for subsequent tiles.
        curl_easy_setopt(curl, CURLOPT_FRESH_CONNECT, i ? 1L : 0L);
        data->used = 0;
        CURLcode answer = curl_easy_perform(curl);
        long status = 0;

        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
        bool image = answer == CURLE_OK && status == 200 && starts_as_image(data);

        if (image && decode(data, gray))
            return status;

        broken = image ? broken + 1 : 0;
        if (status == 404)
            return status;

        if (broken == ATTEMPTS)
            return 0;

        curl_off_t after = 0;

        curl_easy_getinfo(curl, CURLINFO_RETRY_AFTER, &after);
        int delay = broken ? 1 << (broken - 1) : retry_delay(i, after, omp_get_wtime() - t.since);

        if (delay < 0 && answer != CURLE_OK)
            return -(long)answer;

        if (delay < 0)
            return status == 200 ? ERROR_PAGE : status;

        for (; delay > 0 && !unwanted(t); delay--)
            sleep(1);
    }

    return 0;
}

// A missing tile is different from a timeout or an invalid response.
// Both sources use the same Web Mercator grid and row/column order. Only
// cache an image under the source, zoom and position it was requested from.
static long fetch(Client *c, TileSource source, Wanted t, unsigned char *gray) {
    Bytes *data = &c->bytes;
    int64_t key = tile_key(source, t.z, t.x, t.y);
    char url[192];

    data->used = read_cached_tile(&c->disk_cache, key, data->data, MAX_BYTES);
    if (decode(data, gray))
        return 200;

    if (source == WORLD_IMAGERY)
        snprintf(url, sizeof url, ESRI "%d/%d/%d?blankTile=false", t.z, t.y, t.x);
    else
        snprintf(url, sizeof url,
                 "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2025_3857/default/g/%d/%d/%d.jpg",
                 t.z, t.y, t.x);

    long status = request_tile(c, url, t, gray);

    if (status == 200 && data->intact)
        cache_tile(&c->disk_cache, key, data->data, data->used);

    return status;
}

// A child pixel centre is at (i + .5) / 2 - .5 in its parent quadrant.
// Keep the quarter-pixel phase at the boundary between sibling tiles.
void tile_quadrant(const unsigned char *parent, int x, int y, unsigned char *out) {
    for (int j = 0; j < TILE_PX; j++) {
        int v = imax(0, imin(4 * (TILE_PX - 1), 2 * ((y & 1) * TILE_PX + j) - 1));
        const unsigned char *top = parent + (v / 4) * TILE_PX;
        const unsigned char *bottom = parent + imin(v / 4 + 1, TILE_PX - 1) * TILE_PX;

        for (int i = 0; i < TILE_PX; i++) {
            int u = imax(0, imin(4 * (TILE_PX - 1), 2 * ((x & 1) * TILE_PX + i) - 1));
            int a = u / 4, b = imin(a + 1, TILE_PX - 1);
            int first = top[a] * (4 - u % 4) + top[b] * (u % 4);
            int last = bottom[a] * (4 - u % 4) + bottom[b] * (u % 4);

            out[j * TILE_PX + i] = (unsigned char)((first * (4 - v % 4) + last * (v % 4) + 8) / 16);
        }
    }
}

// Only a missing or a broken tile lets another image stand in. After an outage
// a coarser one would go unnoticed. Return why the scan cannot go on.
const char *tile_outage(long esri, long eox) {
    if (esri != 200 && esri != 404 && esri)
        return esri < 0 || esri >= 500 ? "Esri did not answer" : "Esri refused a tile";

    if (eox != 200 && eox != 404 && eox)
        return eox < 0 || eox >= 500 ? "EOX did not answer" : "EOX refused a tile";

    return NULL;
}

static const char *const missing = "incomplete reference imagery";

// Return why there is no image, or NULL.
static const char *tile(Client *c, Wanted t, unsigned char *dst, int pitch) {
    int z = t.z, x = t.x, y = t.y;
    uint64_t key = ((uint64_t)z << 40) | ((uint64_t)x << 20) | (uint64_t)y;
    uint64_t h = key * UINT64_C(11400714819323198485);
    Bucket *group = &memory_cache[(h ^ (h >> 19) ^ (h >> 35)) % BUCKETS];
    Tile *bucket = group->entries;

    // Workers needing the same tile share one fetch. Other buckets proceed.
    pthread_once(&initialized, init_memory_cache);
    pthread_mutex_lock(&group->lock);

    for (int k = 0; k < WAYS; k++) {
        if (bucket[k].gray && bucket[k].key == key) {
            bucket[k].tick = ++group->tick;
            blit(dst, pitch, bucket[k].gray);
            pthread_mutex_unlock(&group->lock);

            return NULL;
        }
    }

    unsigned char *gray = allocate(TILE_PX, TILE_PX);
    long primary = fetch(c, WORLD_IMAGERY, t, gray), alternate = 0, parent = 0;

    if (!primary && !unwanted(t))
        log_line("Esri sent only broken images of tile %d/%d/%d", z, y, x);

    if (primary != 200 && !tile_outage(primary, 0) && !unwanted(t)) {
        // Avoid bursts of concurrent requests along an entire coastline.
        pthread_mutex_lock(&sentinel);
        alternate = fetch(c, SENTINEL, t, gray);
        pthread_mutex_unlock(&sentinel);
    }

    const char *problem = tile_outage(primary, alternate);

    // Some ocean tiles stop one zoom level earlier. Only use an actual
    // parent image if neither source has one of this level.
    if (primary != 200 && alternate != 200 && !problem && z > 0 && !unwanted(t)) {
        unsigned char *pixels = allocate(TILE_PX, TILE_PX);

        parent = fetch(c, WORLD_IMAGERY, (Wanted){z - 1, x / 2, y / 2, t.since, t.cancelled}, pixels);
        problem = tile_outage(parent, 0);
        if (parent == 200)
            tile_quadrant(pixels, x, y, gray);

        free(pixels);
    }

    if (primary != 200 && alternate != 200 && parent != 200) {
        if (!unwanted(t))
            log_line("Unavailable reference tile %d/%d/%d (Esri %ld, Sentinel %ld, parent %ld)", z, y, x,
                     primary, alternate, parent);

        free(gray);
        pthread_mutex_unlock(&group->lock);

        return problem && !unwanted(t) ? problem : missing;
    }

    blit(dst, pitch, gray);
    int which = 0;

    for (int k = 1; k < WAYS; k++)
        if (bucket[k].tick < bucket[which].tick)
            which = k;

    free(bucket[which].gray);
    bucket[which] = (Tile){.key = key, .tick = ++group->tick, .gray = gray};
    pthread_mutex_unlock(&group->lock);

    return NULL;
}

void release_tile_caches(void) {
    for (int i = 0; i < BUCKETS; i++)
        for (int k = 0; k < WAYS; k++) {
            free(memory_cache[i].entries[k].gray);
            memory_cache[i].entries[k] = (Tile){0};
        }

    while (idle) {
        Client *c = idle;

        idle = c->next;
        curl_easy_cleanup(c->curl);
        close_tile_cache(&c->disk_cache);
        free(c->bytes.data);
        free(c);
    }
}

typedef struct {
    int z, x0, y0, width, count;
    int *cells;
    unsigned char *image;
    const char *_Atomic problem;
    atomic_bool failed;
    atomic_int next;
} Mosaic;

static void *fill(void *arg) {
    Mosaic *m = arg;
    Client *client = take_client();

    if (!client) {
        atomic_store(&m->failed, true);

        return NULL;
    }

    while (!atomic_load(&m->failed) && !scan_stopped()) {
        int i = atomic_fetch_add(&m->next, 1);

        if (i >= m->count)
            break;

        int x = m->cells[i] % m->width, y = m->cells[i] / m->width;
        int pitch = m->width * TILE_PX;
        size_t offset = ((size_t)y * pitch + x) * TILE_PX;

        // The time also runs while other workers use the same server.
        Wanted wanted = {m->z, m->x0 + x, m->y0 + y, omp_get_wtime(), &m->failed};

        const char *problem = tile(client, wanted, m->image + offset, pitch), *none = NULL;

        // The first problem is the cause of the others.
        if (problem) {
            atomic_compare_exchange_strong(&m->problem, &none, problem);
            atomic_store(&m->failed, true);
        }
    }

    return_client(client);

    return NULL;
}

static void map_region(const Frame *f, Image dst, int left, int top, int w, int h, double pitch) {
    Point start = xy_at(f, left, top, pitch), a = project(f->ground, start);
    Point dx = sub(project(f->ground, add(start, pt(pitch, 0))), a);
    Point dy = sub(project(f->ground, add(start, pt(0, pitch))), a);
    double level = log2(2 * WORLD / (TILE_PX * length(dx)));
    int z = imax(0, imin(19, (int)ceil(round(level * 1e8) / 1e8)));
    double meters = 2 * WORLD / (TILE_PX * (1 << z));

    a = pt((a.x + WORLD) / meters - .5, (WORLD - a.y) / meters - .5);
    dx = pt(dx.x / meters, -dx.y / meters);
    dy = pt(dy.x / meters, -dy.y / meters);
    Point center = add(a, add(mul(dx, w * .5), mul(dy, h * .5)));
    Point half =
        pt((fabs(dx.x) * w + fabs(dy.x) * h) * .5 + 2, (fabs(dx.y) * w + fabs(dy.y) * h) * .5 + 2);
    int x0 = (int)floor((center.x - half.x) / TILE_PX), y0 = (int)floor((center.y - half.y) / TILE_PX);
    int x1 = (int)ceil((center.x + half.x) / TILE_PX), y1 = (int)ceil((center.y + half.y) / TILE_PX);

    if (x0 < 0 || y0 < 0 || x1 > (1 << z) || y1 > (1 << z) || x1 <= x0 || y1 <= y0)
        reject("invalid map footprint");

    if (area(x1 - x0, y1 - y0) > 1600) {
        if (w >= h && w > 1) {
            map_region(f, dst, left, top, w / 2, h, pitch);
            map_region(f, dst, left + w / 2, top, w - w / 2, h, pitch);
        } else if (h > 1) {
            map_region(f, dst, left, top, w, h / 2, pitch);
            map_region(f, dst, left, top + h / 2, w, h - h / 2, pitch);
        } else
            reject("invalid image scale");

        return;
    }

    Mosaic mosaic = {.z = z, .x0 = x0, .y0 = y0, .width = x1 - x0};

    mosaic.cells = temporary(area(x1 - x0, y1 - y0), sizeof(int));
    mosaic.image = temporary(area(x1 - x0, y1 - y0), TILE_PX * TILE_PX);
    // Project tile corners onto the two perpendicular axes of the film.
    double span = length(dx);
    double pad = (fabs(dx.x) + fabs(dx.y)) * 128 / span + 2;

    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
            Point d = sub(pt(x * TILE_PX + 128, y * TILE_PX + 128), center);
            if (fabs(dot2(d, dx)) / span <= w * span * .5 + pad &&
                fabs(dot2(d, dy)) / span <= h * span * .5 + pad)
                mosaic.cells[mosaic.count++] = (y - y0) * mosaic.width + x - x0;
        }

    pthread_t workers[MAX_FETCHES - 1];
    int n = 0;
    // Divide the same fetch capacity across concurrently fitted regions.
    bool serial = !omp_in_parallel();
    int budget = imin(MAX_FETCHES, imax(1, 2 * app.threads / imax(1, atomic_load(&app.active))));
    int team = omp_get_num_threads();
    int wanted = imax(1, budget / team + (omp_get_thread_num() < budget % team));

    if (serial)
        atomic_fetch_add(&app.fetching, 1);

    for (int i = 1; i < imin(wanted, mosaic.count); i++)
        if (!pthread_create(&workers[n], NULL, fill, &mosaic))
            n++;

    fill(&mosaic);
    // Only this thread notices that another part of the scan has failed.
    if (scan_stopped())
        atomic_store(&mosaic.failed, true);

    for (int j = 0; j < n; j++)
        pthread_join(workers[j], NULL);

    if (serial)
        atomic_fetch_sub(&app.fetching, 1);

    const char *problem = atomic_load(&mosaic.problem);

    // An outage says nothing about this part of the film.
    if (problem && problem != missing)
        abandon(problem);

    if (scan_stopped() || atomic_load(&mosaic.failed))
        reject("%s", missing);

    int stride = mosaic.width * TILE_PX;

    a = sub(a, pt(TILE_PX * x0, TILE_PX * y0));

    for (int y = 0; y < h; y++) {
        int u = (int)lrint((a.x + y * dy.x) * 1024) + 16;
        int v = (int)lrint((a.y + y * dy.y) * 1024) + 16;

        for (int x = 0; x < w; x++) {
            int sx = (u + (int)lrint(x * dx.x * 1024)) >> 5, sy = (v + (int)lrint(x * dx.y * 1024)) >> 5;
            int i = sx >> 5, j = sy >> 5, p = sx & 31, q = sy & 31;

            if (i < 0 || i + 1 >= stride || j < 0 || j + 1 >= (y1 - y0) * TILE_PX)
                reject("outside reference mosaic");

            const unsigned char *row = mosaic.image + j * stride + i;
            int upper = row[0] * (32 - p) + row[1] * p,
                lower = row[stride] * (32 - p) + row[stride + 1] * p;

            *at(dst, left + x, top + y) = (float)((upper * (32 - q) + lower * q + 512) >> 10);
        }
    }

    discard(mosaic.cells);
    discard(mosaic.image);
}

Image esri(const Frame *f, double pitch) {
    int w = (int)ceil(f->w / pitch), h = (int)ceil(f->h / pitch);
    Image dst = image(w, h);

    map_region(f, dst, 0, 0, w, h, pitch);
    match_aperture(dst, fmin(f->scale.x, f->scale.y) / (10. * pitch));

    return dst;
}
