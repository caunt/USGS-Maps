#include "road.h"
#include <geos_c.h>
#include <stdlib.h>
#include <string.h>

static void sections(RoadData *data, Point *line, int count, int64_t key) {
    double *dist = temporary((size_t)count, sizeof(double));

    for (int i = 1; i < count; i++)
        dist[i] = dist[i - 1] + length(sub(line[i], line[i - 1])) * 10;

    double total = dist[count - 1];

    if (total >= 62) {
        double span = fmin(100, total - 4);
        int n = 1 + (int)((total - span) / 115.);
        // Consecutive sections never overlap. Walk the way just once.
        int k = 1;

        for (int j = 0; j < n; j++) {
            Section s = {.key = key};
            double start = n > 1 ? (total - span) * j / (n - 1) : (total - span) / 2;

            for (int i = 0; i < SLICES; i++) {
                double pos = start + span * i / (SLICES - 1);

                while (k < count - 1 && dist[k] <= pos)
                    k++;

                double scale = (pos - dist[k - 1]) / fmax(1e-12, dist[k] - dist[k - 1]);

                s.path[i] = add(line[k - 1], mul(sub(line[k], line[k - 1]), scale));
                s.center = add(s.center, s.path[i]);
            }

            s.center = mul(s.center, 1. / SLICES);
            Point direction = sub(s.path[SLICES - 1], s.path[0]);
            double len = length(direction);

            if (len * 10 <= span * .985)
                continue;

            s.normal = pt(direction.y / len, -direction.x / len);
            if (data->n == data->capacity) {
                data->capacity = data->capacity ? data->capacity * 2 : 2048;
                Section *fresh = temporary((size_t)data->capacity, sizeof(Section));

                if (data->n)
                    memcpy(fresh, data->section, (size_t)data->n * sizeof(Section));

                discard(data->section);
                data->section = fresh;
            }

            data->section[data->n++] = s;
        }
    }

    discard(dist);
}

RoadData *roads(const Frame *f) {
    Bounds b = {INFINITY, INFINITY, -INFINITY, -INFINITY};

    for (int i = 0; i < 4; i++) {
        Point p = project(f->ground, add(f->origin, pt(i & 1 ? f->w : 0, i & 2 ? f->h : 0)));

        b.left = fmin(b.left, p.x);
        b.right = fmax(b.right, p.x);
        b.top = fmin(b.top, p.y);
        b.bottom = fmax(b.bottom, p.y);
    }

    sqlite3 *db = database("data/lines.db", SQLITE_OPEN_READONLY);

    if (!db)
        reject("missing road reference");

    // Sort only the selected integer IDs and read the larger geometries in
    // key order. The index and temporary sort belong to this connection.
    sqlite3_exec(db, "PRAGMA temp_store=MEMORY", NULL, NULL, NULL);
    RoadData *data = temporary(1, sizeof(RoadData));
    GEOSContextHandle_t geo = GEOS_init_r();
    sqlite3_stmt *s = NULL;
    int rc = sqlite3_prepare_v2(
        db,
        "SELECT id,geom FROM ways WHERE kind=1 AND id IN "
        "(SELECT id FROM coords WHERE xmax>=? AND xmin<=? AND ymax>=? AND ymin<=?) ORDER BY id",
        -1, &s, NULL);

    if (rc == SQLITE_OK) {
        sqlite3_bind_double(s, 1, b.left);
        sqlite3_bind_double(s, 2, b.right);
        sqlite3_bind_double(s, 3, b.top);
        sqlite3_bind_double(s, 4, b.bottom);

        while ((rc = sqlite3_step(s)) == SQLITE_ROW && !atomic_load(&app.stop)) {
            GEOSGeometry *line = GEOSGeomFromWKB_buf_r(geo, sqlite3_column_blob(s, 1),
                                                       (size_t)sqlite3_column_bytes(s, 1));
            const GEOSCoordSequence *seq = line ? GEOSGeom_getCoordSeq_r(geo, line) : NULL;
            unsigned n = 0;

            if (seq && GEOSCoordSeq_getSize_r(geo, seq, &n) && n >= 2) {
                Point *points = temporary(n, sizeof(Point));

                for (unsigned j = 0; j < n; j++) {
                    Point p;

                    GEOSCoordSeq_getXY_r(geo, seq, j, &p.x, &p.y);
                    points[j] = project(f->plane, p);
                }

                sections(data, points, (int)n, sqlite3_column_int64(s, 0));
                discard(points);
            }

            if (line)
                GEOSGeom_destroy_r(geo, line);
        }
    }

    sqlite3_finalize(s);
    sqlite3_close(db);
    GEOS_finish_r(geo);
    if (rc != SQLITE_DONE || !data->n)
        reject("no road measurements");

    return data;
}

static bool fitting_road(const Section *s) {
    if (s->key % 5 == 0)
        return false;

    for (int i = 0; i < 4; i++) {
        int x = (int)floor((s->center.x + .5 + (i & 1 ? 6 : -6)) / 48);
        int y = (int)floor((s->center.y + .5 + (i & 2 ? 6 : -6)) / 48);

        if ((x * 37 + y * 19) % 3 == 0)
            return false;
    }

    return true;
}

void filter_rows(const float *src, float *out, int rows, int n, double sigma) {
    int r = (int)(4 * sigma + .5);

    if (r > 256 || n > WIDE_LANE)
        reject("invalid profile filter");

    double weights[257], sum = 0;

    for (int i = 0; i <= r; i++) {
        weights[i] = exp(-.5 * i * i / (sigma * sigma));
        sum += weights[i] * (i ? 2 : 1);
    }

    for (int i = 0; i <= r; i++)
        weights[i] /= sum;

    for (int j = 0; j < rows; j++) {
        double padded[WIDE_LANE + 512], acc[WIDE_LANE] = {0};

        for (int k = 0; k < n; k++)
            padded[k + r] = src[j * n + k];

        for (int k = 0; k < r; k++) {
            int z = k % (2 * n);

            if (z >= n)
                z = 2 * n - 1 - z;

            padded[r - 1 - k] = src[j * n + z];
            padded[n + r + k] = src[j * n + n - 1 - z];
        }

        for (int k = 0; k < n; k++)
            acc[k] = padded[k + r] * weights[0];

        for (int i = 1; i <= r; i++)
            for (int k = 0; k < n; k++)
                acc[k] += weights[i] * (padded[k + r - i] + padded[k + r + i]);

        for (int k = 0; k < n; k++)
            out[j * n + k] = (float)acc[k];
    }
}

static void ribbons(float *raw, float *out) {
    float g[SLICES * LANE], low[SLICES * LANE];

    filter_rows(raw, g, SLICES, LANE, ROAD_SIGMA / .5);
    filter_rows(g, low, SLICES, LANE, 10);

    for (int j = 0; j < SLICES; j++) {
        float *a = g + j * LANE, *b = low + j * LANE;
        double power = 0;

        for (int k = 0; k < LANE; k++) {
            double d = a[k] - b[k];

            power += d * d;
        }

        double scale = sqrt(power / LANE + 4);

        for (int k = 12; k < LANE - 12; k++) {
            double strength = .5 * (a[k] - b[k]);

            for (int s = 7; s <= 12; s += 5) {
                double x = a[k] - a[k - s], y = a[k] - a[k + s];

                if (x * y > 0)
                    strength += .25 * copysign(fmin(fabs(x), fabs(y)), x);
            }

            out[k] += (float)(2 * tanh(strength / scale) / SLICES);
        }
    }
}

typedef struct {
    int64_t block;
    int index;
} Group;

static int group_order(const void *a, const void *b) {
    const Group *u = a, *v = b;

    return (u->block > v->block) - (u->block < v->block);
}

static void read_group(const Frame *f, Readings *r, const Group *groups, int count, bool training) {
    const Sheet *s = f->camera.sheet + r->obs[groups[0].index].sheet;
    Point *path = temporary(area(count, SLICES), sizeof(Point));
    Point *step = temporary(area(count, SLICES), sizeof(Point));
    double l = s->w, t = s->h, right = 0, bottom = 0;
    int workers = imin(count, parallelism());

#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1) reduction(min : l, t)   \
    reduction(max : right, bottom)

    for (int j = 0; j < count; j++) {
        const Section *way = r->obs[groups[j].index].way;
        Point delta = mul(way->normal, .8);

        for (int i = 0; i < SLICES; i++) {
            Point xy = way->path[i];
            Point p = project(s->transform, scan_point(&f->camera, xy));
            Point a = project(s->transform, scan_point(&f->camera, add(xy, delta)));
            Point b = project(s->transform, scan_point(&f->camera, sub(xy, delta)));
            Point v = mul(sub(a, b), 1. / 16);

            path[j * SLICES + i] = p;
            step[j * SLICES + i] = v;
            l = fmin(l, p.x - 70 * fabs(v.x));
            t = fmin(t, p.y - 70 * fabs(v.y));
            right = fmax(right, p.x + 70 * fabs(v.x));
            bottom = fmax(bottom, p.y + 70 * fabs(v.y));
        }
    }

    Rect box = {imax(0, (int)floor(l - 3)), imax(0, (int)floor(t - 3)), imin(s->w, (int)ceil(right + 4)),
                imin(s->h, (int)ceil(bottom + 4))};
    int width = box.right - box.left, height = box.bottom - box.top;

    if (width <= 0 || height <= 0)
        reject("empty road sample");

    Image pixels = read_sheet(s, box, width, height);

#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)

    for (int j = 0; j < count; j++) {
        Profile *prof = r->obs[groups[j].index].profile;
        float raw[SLICES * LANE];
        int valid = 0;

        for (int i = 0; i < SLICES; i++) {
            Point p = sub(path[j * SLICES + i], pt(box.left, box.top)), v = step[j * SLICES + i];
            int half = training ? 60 : 140;

            for (int k = -half; k <= half; k++) {
                Point q = add(p, mul(v, .5 * k));
                float value = (q.x < 0 || q.x > width - 1 || q.y < 0 || q.y > height - 1)
                                  ? 0
                                  : linear(pixels, q.x, q.y);

                if (abs(k) <= 60) {
                    raw[i * LANE + k + 60] = value;
                    valid += value > 1;
                }

                if (!training)
                    prof->rows[i < 8 ? 0 : i < 17 ? 1 : 2][k + 140] += value;
            }
        }

        if (valid > .98 * SLICES * LANE) {
            ribbons(raw, prof->line);
            if (!training)
                for (int k = 0; k < WIDE_LANE; k++)
                    for (int v = 0; v < 3; v++)
                        prof->rows[v][k] /= v == 1 ? 9.f : 8.f;
        } else
            memset(prof, 0, sizeof *prof);
    }

    discard(path);
    discard(step);
    discard(pixels.p);
}

Readings native_profiles(const Frame *f, RoadData *data, bool training) {
    Readings r = {.obs = temporary((size_t)data->n, sizeof(Observation))};
    Group *groups = temporary((size_t)data->n, sizeof(Group));

    for (int j = 0; j < data->n; j++) {
        Section *way = data->section + j;
        Point xy = scan_point(&f->camera, way->center);
        Observation obs = {.sheet = -1, .way = way};
        Point best = {0};

        for (int i = 0; i < f->camera.n; i++) {
            Sheet *s = f->camera.sheet + i;
            Point p = project(s->transform, xy);
            double margin = fmin(p.x - s->clip.left, s->clip.right - p.x);

            if (margin > 30 && p.y >= s->clip.top + 30 && p.y < s->clip.bottom - 30 &&
                sheet_weight(s, p.x) > obs.margin) {
                obs.sheet = i;
                obs.margin = sheet_weight(s, p.x);
                best = p;
            }
        }

        if (obs.sheet < 0)
            continue;

        if (!way->hidden && (training ? fitting_road(way) : way->key % 5 == 0)) {
            obs.profile = temporary(1, sizeof(Profile));
            groups[r.measured++] = (Group){
                ((int64_t)obs.sheet << 40) + ((int64_t)(best.x / 4096) << 20) + (int64_t)(best.y / 8192),
                r.n};
        }

        r.obs[r.n++] = obs;
    }

    if (r.n < 30 || r.measured < 30)
        reject("insufficient independent road sections");

    qsort(groups, (size_t)r.measured, sizeof(Group), group_order);

    for (int i = 0; i < r.measured;) {
        if (atomic_load(&app.stop))
            reject("stopped");

        int stop = i + 1;

        while (stop < r.measured && groups[i].block == groups[stop].block)
            stop++;

        read_group(f, &r, groups + i, stop - i, training);
        i = stop;
    }

    discard(groups);

    return r;
}

enum { CHUNK = 1024, EDGE = 24 };

typedef struct {
    const Frame *f;
    const RoadData *data;
    Profile *views;
    int across;
} MapReader;

static void read_map(int index, void *arg) {
    const MapReader *m = arg;
    Frame part = *m->f;
    Point corner = add(part.origin, pt(index % m->across * CHUNK, index / m->across * CHUNK));
    Point step = sub(project(part.ground, add(corner, pt(1, 0))), project(part.ground, corner));
    // The pixels of the zoom level that the fit already uses, never finer.
    double pitch = 1.01 * 2 * WORLD / ((double)TILE * (1 << 14)) / length(step);
    Image map = {0};
    void *mark = checkpoint();

    part.scale = (Point){0};
    part.origin = sub(corner, pt(EDGE, EDGE));
    part.w = part.h = CHUNK + 2 * EDGE;

    for (int i = 0; i < m->data->n; i++) {
        const Section *s = m->data->section + i;
        Point p = sub(s->center, corner);

        if (p.x < 0 || p.y < 0 || p.x >= CHUNK || p.y >= CHUNK)
            continue;

        if (!map.p)
            map = esri(&part, pitch);

        float raw[SLICES * LANE];
        Profile *view = m->views + i;

        for (int j = 0; j < SLICES; j++)
            for (int k = 0; k < WIDE_LANE; k++) {
                Point q = add(s->path[j], mul(s->normal, .05 * (k - WIDE_LANE / 2)));

                q = add(sub(q, part.origin), pt(.5, .5));
                float v = linear(map, q.x / pitch - .5, q.y / pitch - .5);
                int lane = k - (WIDE_LANE - LANE) / 2, row = j < 8 ? 0 : j < 17 ? 1 : 2;

                view->rows[row][k] += v / (row == 1 ? 9.f : 8.f);
                if (lane >= 0 && lane < LANE)
                    raw[j * LANE + lane] = v;
            }

        ribbons(raw, view->line);
    }

    rewind_work(mark);
}

// Read every section of the mapped roads on the reference picture.
Profile *map_views(const Frame *f, const RoadData *data) {
    MapReader m = {f, data, temporary((size_t)data->n, sizeof(Profile)), f->w / CHUNK + 1};

    parallel_for(m.across * (f->h / CHUNK + 1), read_map, &m);

    return m.views;
}
