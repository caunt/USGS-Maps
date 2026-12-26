#pragma once
#include <json-c/json.h>
#include <math.h>
#include <omp.h>
#include <openssl/types.h>
#include <sqlite3.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define EARTH 6378137.0
#define WORLD (M_PI * EARTH)
#define TILE 512
#define MAX_SHEETS 120
#define NEAREST_CONTROLS 48
#define ESRI "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/"
typedef struct json_object Json;

typedef struct {
    double x, y;
} Point;

typedef struct {
    double v[9];
} Matrix;

typedef struct {
    int w, h;
    double gap;
    Point origin;
    Point *v;
} Grid;

typedef struct {
    int left, top, right, bottom;
} Rect;

typedef struct {
    char path[128], name[160];
    int w, h;
    Rect clip;
    double dots_per_m;
    Matrix transform;
    int clarity;
} Sheet;

static inline double sheet_weight(const Sheet *s, double x) {
    return s->clarity + fmin(x - s->clip.left, s->clip.right - x) / s->w;
}

typedef struct {
    Matrix axis, camera;
    double bounds[4], theta;
    Point span, nadir; // The nadir is on the map, below the camera.
    Point drift;       // How far the camera flies while it turns by one radian.
    double curve;      // How fast the earth falls away from the map around the nadir.
    double row;        // The row of the film that sweeps along a straight line.
    bool flip;
    Grid base, grid;
    int n;
    Sheet *sheet;
} Camera;

typedef struct {
    int index;
    double cover;
} Location;

typedef struct {
    int cells, image_count, road_count, supported;
    double image[3], roads[3];
} Scores;

typedef struct {
    Camera camera;
    Location *places;
    int nplaces, cells;
    Scores checks[6];
} Map;

typedef struct {
    char id[56], day[16], dataset[32], label[64], product[80];
    char *coords;
    double mpp;
    int64_t bytes;
    atomic_bool archived, downloading;
    atomic_int_fast64_t received, rate;

    _Atomic(Map *) map;
} Film;

typedef struct {
    char id[24], parent[24], *en;
    double lat, lon, area;
    atomic_int count, visits;
} Place;

typedef struct {
    Film *film;
    Place *place;
    int nfilms, nplaces, port, threads;
    char *username, *token;
    int64_t started, total_bytes;
    atomic_int active, fetching, failed, published, transfers;
    atomic_bool stop;
} Application;

extern Application app;

static inline Point pt(double x, double y) {
    return (Point){x, y};
}

static inline Point add(Point a, Point b) {
    return pt(a.x + b.x, a.y + b.y);
}

static inline Point sub(Point a, Point b) {
    return pt(a.x - b.x, a.y - b.y);
}

static inline Point mul(Point a, double k) {
    return pt(a.x * k, a.y * k);
}

static inline double dot2(Point a, Point b) {
    return a.x * b.x + a.y * b.y;
}

static inline double len2(Point a) {
    return dot2(a, a);
}

static inline double length(Point a) {
    return sqrt(len2(a));
}

// A short strip can have fewer windows than cores. Divide the remaining
// threads among those windows, including any remainder exactly once.
static inline int parallelism(void) {
    if (omp_get_level() > 1)
        return 1;

    int computing = atomic_load(&app.active) - atomic_load(&app.fetching);
    int threads = app.threads / (computing > 0 ? computing : 1);

    if (omp_in_parallel()) {
        int team = omp_get_num_threads();

        threads = threads / team + (omp_get_thread_num() < threads % team);
    }

    return threads > 0 ? threads : 1;
}

static inline double clamp(double x, double min, double max) {
    if (x >= min && x <= max)
        return x;

    return fmin(max, fmax(min, x));
}

static inline int imin(int x, int y) {
    return x < y ? x : y;
}

static inline int imax(int x, int y) {
    return x > y ? x : y;
}

static inline size_t area(int w, int h) {
    return (size_t)w * (size_t)h;
}

static inline Matrix identity(void) {
    return (Matrix){{1, 0, 0, 0, 1, 0, 0, 0, 1}};
}

static inline Point project(Matrix a, Point p) {
    const double *m = a.v;
    double r = 1.0 / (m[6] * p.x + m[7] * p.y + m[8]);

    return pt((m[0] * p.x + m[1] * p.y + m[2]) * r, (m[3] * p.x + m[4] * p.y + m[5]) * r);
}

static inline Point sample_grid(const Grid *g, Point p) {
    if (!g->v)
        return pt(0, 0);

    double x = clamp((p.x - g->origin.x) / g->gap, 0, g->w - 1.000001);
    double y = clamp((p.y - g->origin.y) / g->gap, 0, g->h - 1.000001);
    int i = (int)x, j = (int)y;
    double u = x - i, v = y - j;
    const Point *a = g->v + (size_t)j * g->w + i, *b = a + g->w;
    Point t = add(mul(a[0], (1 - u) * (1 - v)), mul(a[1], u * (1 - v)));

    return add(add(t, mul(b[0], (1 - u) * v)), mul(b[1], u * v));
}

Matrix compose(Matrix a, Matrix b);
Matrix inverse(Matrix a);
Point mercator(Point lonlat);
Point lonlat(Point world);
Point negative(const Camera *c, Point world);
Point scan_point(const Camera *c, Point xy);
Point camera_point(const Camera *c, Point xy);
double view_angle(const Camera *c, Point view);
Point level_ground(const Camera *c, Point map);
Point film_view(const Camera *c, Point film);
Point into_view(const Camera *c, Point map);
Point out_of_view(const Camera *c, Point view);
void camera_row(const Camera *c, Point start, double step, int n, Point *out);
void smooth_points(Point *out, const double *samples, const intptr_t *ids, const double *dist, size_t n,
                   int k, double radius);
void correlate20(float *out, const float *image, const float *target, int h, int w, const int *pixels,
                 int n);

void log_line(const char *format, ...) __attribute__((format(printf, 1, 2)));
void *allocate(size_t count, size_t size);
bool copy_text(char *dst, size_t cap, const char *text);
Json *get(Json *object, const char *name);
const char *string_field(Json *obj, const char *key);
bool valid_id(const char *value);
sqlite3 *database(const char *path, int flags);
bool load_catalog(void);
void clear_catalog(void);
int place_index(const char *code);
const Location *coverage(const Map *m, int i);
void release_map(Map *m);
bool publish(Film *film, Map *m);
void *serve(void);
void stop_serving(void *server);
bool download(Film *film);
bool ocean_tile(int north, int east);
bool prepare(Film *film, Camera *camera);
Map *realign(Film *film);
void release_tile_caches(void);

unsigned char *map_tile(const Camera *camera, int zoom, int x, int y, size_t *length_out);

Json *activity(void);

bool file_hash(const char *path, const EVP_MD *hash, char hex[65]);

const char *failure_reason(void);
