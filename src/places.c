#include "road.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int film_position(double *x, double *y, void *data) {
    const Camera *c = data;
    Point p = negative(c, pt(*x, *y));

    *x = p.x;
    *y = p.y;

    return isfinite(*x) && isfinite(*y);
}

static GEOSGeometry *exposure(GEOSContextHandle_t context, const Camera *c) {
    GEOSGeometry *all = NULL;

    for (int j = 0; j < c->n; j++) {
        const Sheet *s = &c->sheet[j];
        Matrix back = inverse(s->transform);
        GEOSCoordSequence *points = GEOSCoordSeq_create_r(context, 5, 2);

        for (int i = 0; i < 5; i++) {
            Point p = project(back, pt((i == 1 || i == 2) ? s->clip.right : s->clip.left,
                                       (i == 2 || i == 3) ? s->clip.bottom : s->clip.top));

            GEOSCoordSeq_setXY_r(context, points, (unsigned)i, p.x, p.y);
        }

        GEOSGeometry *ring = GEOSGeom_createLinearRing_r(context, points);
        GEOSGeometry *shape = GEOSGeom_createPolygon_r(context, ring, NULL, 0);

        if (!all)
            all = shape;
        else {
            GEOSGeometry *joined = GEOSUnion_r(context, all, shape);

            GEOSGeom_destroy_r(context, all);
            GEOSGeom_destroy_r(context, shape);
            all = joined;
        }

        if (!all)
            return NULL;
    }

    return all;
}

// The share of a settlement on the photograph and the middle of that part.
double place_overlap(GEOSContextHandle_t g, const GEOSGeometry *poly, const GEOSGeometry *frame,
                     Camera *camera, Point *middle) {
    GEOSGeometry *boundary = GEOSDensify_r(g, poly, 5.);
    GEOSGeometry *points = boundary ? GEOSGeom_transformXY_r(g, boundary, film_position, camera) : NULL;

    if (boundary)
        GEOSGeom_destroy_r(g, boundary);

    if (!points)
        return -1;

    // Point-only settlements have no area to divide by. Test their
    // projected location against the same photo footprint as a polygon.
    if (GEOSGeomTypeId_r(g, poly) == GEOS_POINT) {
        int covered = GEOSisEmpty_r(g, points) ? 2 : GEOSCovers_r(g, frame, points);

        if (covered == 1 &&
            (!GEOSGeomGetX_r(g, points, &middle->x) || !GEOSGeomGetY_r(g, points, &middle->y)))
            covered = 2;

        GEOSGeom_destroy_r(g, points);

        return covered == 2 ? -1. : covered;
    }

    GEOSGeometry *valid = GEOSMakeValid_r(g, points);

    GEOSGeom_destroy_r(g, points);
    if (!valid)
        return -1;

    GEOSGeometry *part = GEOSIntersection_r(g, valid, frame);
    double total = 0, inside = 0;
    bool ok = part && GEOSArea_r(g, valid, &total) && GEOSArea_r(g, part, &inside);
    GEOSGeometry *center = ok && inside > 0 ? GEOSGetCentroid_r(g, part) : NULL;

    if (inside > 0)
        ok = center && GEOSGeomGetX_r(g, center, &middle->x) && GEOSGeomGetY_r(g, center, &middle->y);

    if (center)
        GEOSGeom_destroy_r(g, center);

    if (part)
        GEOSGeom_destroy_r(g, part);

    GEOSGeom_destroy_r(g, valid);

    return ok && total > 0 ? fmin(1., inside / total) : -1.;
}

static bool within(const Tree *tree, Point p, double radius) {
    Neighbour near;

    return nearest(tree, p, 1, &near) && near.distance <= radius;
}

// Without a verdict of its roads, the image has to measure the settlement
// if it shows any ground there.
static bool road_check(GEOSContextHandle_t g, const GEOSGeometry *poly, const RoadTest *test,
                       const Ground *ground, Point middle, Scores *stats, Accuracy *errors, int *total) {
    double l, t, r, b;

    if (!GEOSGeom_getExtent_r(g, poly, &l, &t, &r, &b))
        return false;

    const GEOSPreparedGeometry *prepared = GEOSPrepare_r(g, poly);

    if (!prepared)
        return false;

    Indices choices =
        around(test->world_index, pt((l + r) * .5, (t + b) * .5), hypot(r - l, b - t) * .5);
    int n = 0;

    for (int k = 0; k < choices.n; k++) {
        int j = choices.ids[k];
        Point p = test->world[j];

        if (GEOSPreparedContainsXY_r(g, prepared, p.x, p.y) != 1)
            continue;

        // A settlement under cloud cannot show its roads.
        *total += test->shown[j] || isfinite(test->error[j]);
        if (isfinite(test->error[j]))
            choices.ids[n++] = j;
    }

    GEOSPreparedGeom_destroy_r(g, prepared);
    *errors = road_accuracy(test, choices.ids, n);
    discard(choices.ids);

    if (errors->n > 0) {
        bool ok = n * 5 >= *total && errors->within;

        stats->supported += ok;

        return ok;
    }

    if (!isfinite(middle.x))
        return true;

    return within(ground->measured, middle, AREA_RADIUS) ||
           !(within(ground->seen, middle, AREA_RADIUS) ||
             within(ground->blocks, middle, 10 * PATCH * M_SQRT1_2));
}

void check_places(const Frame *f, Map *map, const RoadTest *test, const Ground *ground, Scores *scores,
                  int phase, Misses *misses) {
    Bounds bounds = {INFINITY, INFINITY, -INFINITY, -INFINITY};

    for (int j = 0; j < 4; j++) {
        Point p = lonlat(project(f->ground, add(f->origin, pt(j & 1 ? f->w : 0, j & 2 ? f->h : 0))));

        bounds.left = fmin(bounds.left, p.x);
        bounds.right = fmax(bounds.right, p.x);
        bounds.top = fmin(bounds.top, p.y);
        bounds.bottom = fmax(bounds.bottom, p.y);
    }

    bool *named = temporary((size_t)app.nplaces, sizeof(bool));
    char path[124];

    snprintf(path, sizeof path, "store/%s/index.json", f->film->id);
    Json *info = json_object_from_file(path), *requested = get(info, "places");

    if (json_object_is_type(requested, json_type_array)) {
        for (size_t i = 0; i < json_object_array_length(requested); i++) {
            const char *name = json_object_get_string(json_object_array_get_idx(requested, i));
            int k = name ? place_index(name) : -1;

            if (k >= 0)
                named[k] = true;
        }
    }

    json_object_put(info);
    sqlite3 *db = database("data/places.sqlite", SQLITE_OPEN_READONLY);

    if (!db)
        reject("missing place boundaries");

    sqlite3_stmt *s = NULL;
    int status =
        sqlite3_prepare_v2(db,
                           "SELECT id,wkb FROM places WHERE (level=4 OR k='K') AND wkb IS NOT NULL "
                           "AND lon BETWEEN ? AND ? AND lat BETWEEN ? AND ? ORDER BY id",
                           -1, &s, NULL);
    GEOSContextHandle_t g = GEOS_init_r();
    GEOSGeometry *outline = exposure(g, &f->camera);
    Camera camera = f->camera;
    int n = 0;
    bool failed = false;
    Location *entries = temporary((size_t)app.nplaces, sizeof(Location));

    misses->places = 0;
    if (status == SQLITE_OK && outline) {
        sqlite3_bind_double(s, 1, bounds.left - .25);
        sqlite3_bind_double(s, 2, bounds.right + .25);
        sqlite3_bind_double(s, 3, bounds.top - .25);
        sqlite3_bind_double(s, 4, bounds.bottom + .25);

        while ((status = sqlite3_step(s)) == SQLITE_ROW) {
            const char *code = (const char *)sqlite3_column_text(s, 0);
            int i = place_index(code);

            if (i < 0 || n >= app.nplaces)
                break;

            GEOSGeometry *poly =
                GEOSGeomFromWKB_buf_r(g, sqlite3_column_blob(s, 1), (size_t)sqlite3_column_bytes(s, 1));

            if (!poly)
                break;

            Point middle = {INFINITY, INFINITY};
            double ratio = place_overlap(g, poly, outline, &camera, &middle);

            if (ratio > 0) {
                entries[n++] = (Location){i, ratio};
            }

            Accuracy errors = {0};
            int total = 0;
            bool required = ratio != 0 || named[i];
            bool ok =
                !required || (ratio >= 0 && road_check(g, poly, test, ground,
                                                       pt(middle.x * f->scale.x, middle.y * f->scale.y),
                                                       scores, &errors, &total));

            GEOSGeom_destroy_r(g, poly);
            misses->places += required;
            if (ok)
                continue;

            failed = true;
            if (!misses->place[i]) {
                misses->place[i] = true;
                misses->bad_places++;
                log_line("%s bad settlement %s: %d/%d roads, median %.3f m, p80 %.3f m", f->film->id,
                         code, errors.n, total, errors.median, errors.p80);
            }
        }
    }

    sqlite3_finalize(s);
    sqlite3_close(db);
    if (outline)
        GEOSGeom_destroy_r(g, outline);

    GEOS_finish_r(g);
    if (status != SQLITE_DONE || !n || failed)
        miss(misses, "%s settlement coverage failed", f->film->id);

    if (!phase) {
        map->places = allocate((size_t)n, sizeof(Location));
        map->nplaces = n;
        memcpy(map->places, entries, (size_t)n * sizeof(Location));
    } else {
        if (n != map->nplaces)
            reject("inconsistent settlement count");

        for (int i = 0; i < n; i++)
            if (entries[i].index != map->places[i].index)
                reject("inconsistent settlement footprint");
    }

    discard(entries);
    discard(named);
}
