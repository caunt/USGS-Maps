#include "vision.h"
#include <geos_c.h>
#include <stdlib.h>
#include <string.h>

Matrix resize_map(int w, int h, int ow, int oh) {
    double x = (double)w / ow, y = (double)h / oh;

    return (Matrix){{x, 0, (x - 1) / 2, 0, y, (y - 1) / 2, 0, 0, 1}};
}

static void include(Bounds *box, Point p) {
    box->left = fmin(box->left, p.x);
    box->right = fmax(box->right, p.x);
    box->top = fmin(box->top, p.y);
    box->bottom = fmax(box->bottom, p.y);
}

static int convert_world(double *x, double *y, void *data) {
    Point p = mercator(pt(*x, *y));

    *x = p.x;
    *y = p.y;

    return isfinite(p.x) && isfinite(p.y);
}

// The corners of the smallest rectangle around the footprint, and next to
// each of them the nearest corner of the footprint itself.
static bool four_corners(const Film *film, Point corners[4], Point outline[4]) {
    GEOSContextHandle_t geo = GEOS_init_r();
    GEOSGeoJSONReader *reader = GEOSGeoJSONReader_create_r(geo);
    GEOSGeometry *shape = GEOSGeoJSONReader_readGeometry_r(geo, reader, film->coords);

    GEOSGeoJSONReader_destroy_r(geo, reader);
    GEOSGeometry *poly = shape ? GEOSGeom_transformXY_r(geo, shape, convert_world, NULL) : NULL;
    GEOSGeometry *rect = poly ? GEOSMinimumRotatedRectangle_r(geo, poly) : NULL;
    const GEOSGeometry *ring = rect ? GEOSGetExteriorRing_r(geo, rect) : NULL;
    const GEOSCoordSequence *seq = ring ? GEOSGeom_getCoordSeq_r(geo, ring) : NULL;
    bool ok = seq != NULL;

    for (unsigned int i = 0; ok && i < 4; i++)
        ok = GEOSCoordSeq_getXY_r(geo, seq, i, &corners[i].x, &corners[i].y) != 0;

    const GEOSGeometry *edge = ok ? GEOSGetExteriorRing_r(geo, poly) : NULL;
    const GEOSCoordSequence *points = edge ? GEOSGeom_getCoordSeq_r(geo, edge) : NULL;
    unsigned int count = 0;

    ok = points && GEOSCoordSeq_getSize_r(geo, points, &count) != 0;

    for (unsigned int i = 0; ok && i < 4; i++) {
        double closest = INFINITY;

        for (unsigned int j = 0; ok && j < count; j++) {
            Point p;

            ok = GEOSCoordSeq_getXY_r(geo, points, j, &p.x, &p.y) != 0;
            if (len2(sub(p, corners[i])) < closest) {
                closest = len2(sub(p, corners[i]));
                outline[i] = p;
            }
        }
    }

    if (rect)
        GEOSGeom_destroy_r(geo, rect);

    if (poly)
        GEOSGeom_destroy_r(geo, poly);

    if (shape)
        GEOSGeom_destroy_r(geo, shape);

    GEOS_finish_r(geo);

    return ok;
}

static Point film_corner(const Sheet *s, int i) {
    Rect r = s->clip;
    Point p = pt(i == 1 || i == 2 ? r.right : r.left, i >= 2 ? r.bottom : r.top);

    return project(inverse(s->transform), p);
}

static int outer_margin(Image preview, bool right) {
    return imax(blank_margin(preview, right), gutter_margin(preview, right));
}

static void trim_ends(Camera *camera) {
    Sheet *ends[2] = {camera->sheet, camera->sheet};

    for (int side = 0; side < 2; side++) {
        for (int i = 1; i < camera->n; i++) {
            Sheet *next = camera->sheet + i;
            double dx = film_corner(next, side).x - film_corner(ends[side], side).x;

            if (side ? dx > 0 : dx < 0)
                ends[side] = next;
        }
    }

    for (int i = 0; i < camera->n; i++) {
        Sheet *s = camera->sheet + i;
        Rect b = s->clip;
        int w = b.right - b.left, h = b.bottom - b.top;
        Image preview = read_sheet(s, b, imin(1024, w), imin(512, h));

        if (s == ends[0])
            b.left += (int)((int64_t)outer_margin(preview, false) * w / preview.w);

        if (s == ends[1])
            b.right -= (int)((int64_t)outer_margin(preview, true) * w / preview.w);

        s->clip = exposure_rows(preview, b);
        discard(preview.p);
    }
}

Bounds film_extent(const Camera *c) {
    Bounds b = {INFINITY, INFINITY, -INFINITY, -INFINITY};

    for (int i = 0; i < c->n; i++)
        for (int j = 0; j < 4; j++)
            include(&b, film_corner(c->sheet + i, j));

    return b;
}

void frame_axes(Frame *f) {
    const Camera *c = &f->camera;

    f->plane = c->axis;

    for (int i = 0; i < 6; i++)
        f->plane.v[i] *= 4;

    f->plane.v[2] -= .5;
    f->plane.v[5] -= .5;
    f->ground = inverse(f->plane);
}

// The focal length of a panoramic camera in metres, and half its sweep in
// radians. Without a fixed sweep the film length gives the angle.
typedef struct {
    double focal, sweep;
} Optics;

static Optics panoramic_optics(const Film *film) {
    return !strcmp(film->dataset, "corona2")      ? (Optics){.61, .607}
           : !strcmp(film->dataset, "declassiii") ? (Optics){1.524, 0}
                                                  : (Optics){0};
}

// A sweep to one side covers a wider and longer strip far from the nadir.
// The corners of the footprint and of the film fix the plane that turns the
// map into the view of the camera, whatever direction it faced.
static void aim_sweep(Frame *f, const Point shape[4]) {
    Camera *c = &f->camera;
    double tall = cos(.7 * c->theta) / cos(c->theta);
    double terms[8 * 8] = {0}, rhs[8], view[8];

    for (int i = 0; i < 4; i++) {
        Point p = level_ground(c, project(c->axis, shape[i]));
        double side = p.x > c->span.x / 2 ? 1 : -1, edge = p.y > c->span.y / 2 ? 1 : -1;
        Point q = pt(c->span.x / 2 * (1 + side), c->span.y / 2 * (1 + edge * tall));
        const double x[8] = {p.x, p.y, 1, 0, 0, 0, -q.x * p.x, -q.x * p.y};
        const double y[8] = {0, 0, 0, p.x, p.y, 1, -q.y * p.x, -q.y * p.y};

        memcpy(terms + 16 * i, x, sizeof x);
        memcpy(terms + 16 * i + 8, y, sizeof y);
        rhs[2 * i] = q.x;
        rhs[2 * i + 1] = q.y;
    }

    fit_linear(terms, rhs, NULL, 8, 8, 1, view);
    memcpy(c->camera.v, view, sizeof view);
    c->camera.v[8] = 1;
}

// Find the point below the camera and its altitude from the plane that maps
// the ground into the view. Relief moves a point away from the nadir. Return
// the slope of the ground in the view, across and along the flight.
Point locate_nadir(Frame *f) {
    Camera *c = &f->camera;
    const double *b = c->bounds;
    double half = tan(c->theta), unit = 2 * half / c->span.x;
    double tall = 2 * c->theta * (b[3] - b[1]) / (b[2] - b[0]) / (c->span.y * cos(.7 * c->theta));
    Matrix rays = {{unit, 0, -half, 0, tall, -tall * c->span.y / 2, 0, 0, 1}};
    Matrix view = compose(rays, c->camera);
    const double *m = view.v;
    // The two axes of the ground plane, seen by the camera, and its normal.
    double x = m[3] * m[7] - m[6] * m[4], y = m[6] * m[1] - m[0] * m[7], z = m[0] * m[4] - m[3] * m[1];
    double size = sqrt(x * x + y * y + z * z);
    double scale = sqrt(m[0] * m[0] + m[3] * m[3] + m[6] * m[6]);

    f->parallax = size / fabs(x * m[2] + y * m[5] + z * m[8]) * scale;
    c->nadir = project(inverse(view), pt(x / z, y / z));
    c->curve = f->aimed ? 40 * f->parallax / (2 * EARTH) : 0;
    f->steepest = 0;

    for (int side = -1; side <= 1; side += 2) {
        double cosine = (side * half * x + z) / (hypot(half, 1) * size);

        f->steepest = fmax(f->steepest, sqrt(1 - cosine * cosine) / fabs(cosine));
    }

    return pt(x / z, y / z);
}

static void initial_model(Frame *f, Bounds box) {
    Point corners[4], shape[4], center = {0}, axis = {0};

    if (!four_corners(f->film, corners, shape))
        reject("invalid USGS footprint");

    double shortest = INFINITY, longest = 0;

    for (int i = 0; i < 4; i++) {
        Point v = sub(corners[(i + 1) % 4], corners[i]);
        double n = length(v);

        shortest = fmin(shortest, n);
        center = add(center, mul(corners[i], .25));
        if (n > longest) {
            longest = n;
            axis = mul(v, 1 / n);
        }
    }

    if (!(shortest > 1 && longest < 4000000))
        reject("invalid exposure dimensions");

    if (axis.x < 0)
        axis = mul(axis, -1);

    double scale = 1 / cosh(center.y / EARTH) / 40;
    Camera *c = &f->camera;

    c->span = mul(pt(longest, shortest), scale);
    axis = mul(axis, scale);
    c->axis = (Matrix){{axis.x, axis.y, 0, axis.y, -axis.x, 0, 0, 0, 1}};
    Point p = project(c->axis, center);

    c->axis.v[2] = c->span.x / 2 - p.x;
    c->axis.v[5] = c->span.y / 2 - p.y;
    c->bounds[0] = box.left;
    c->bounds[1] = box.top;
    c->bounds[2] = box.right;
    c->bounds[3] = box.bottom;
    Optics optics = panoramic_optics(f->film);
    bool narrow = longest < shortest * 2 && box.right - box.left < 2 * (box.bottom - box.top);

    f->panorama = optics.focal > 0 && !narrow;
    c->camera = identity();
    c->theta = !f->panorama       ? .0001
               : optics.sweep > 0 ? optics.sweep
                                  : (box.right - box.left) / (2 * optics.focal * c->sheet->dots_per_m);
    if (!(c->theta < 1.3))
        reject("invalid sweep angle");

    f->aimed = f->panorama && !optics.sweep;
    c->curve = 0;
    c->drift = pt(0, 0);
    c->row = 0;

    // Knowing the altitude, account for the curvature and aim again.
    for (int pass = 0; pass < (f->aimed ? 4 : 1); pass++) {
        if (f->aimed)
            aim_sweep(f, shape);

        f->tilt = locate_nadir(f);
    }

    f->held = f->aimed;

    // No camera looks that close to the horizon. Without a usable footprint
    // start from a sweep around the nadir.
    if (f->aimed && !(f->steepest < tan(1.4))) {
        c->camera = identity();
        c->curve = 0;
        f->held = false;
        locate_nadir(f);
    }

    frame_axes(f);
    f->scale = pt(40 * c->span.x / (box.right - box.left), 40 * c->span.y / (box.bottom - box.top));
}

static void scan_areas(const Frame *f, Bounds box, Areas *areas) {
    const Camera *camera = &f->camera;
    int w = (int)ceil((box.right - box.left) * f->scale.x / 2500);
    int h = (int)ceil((box.bottom - box.top) * f->scale.y / 2500);

    if (w < 1 || h < 1 || area(w, h) > 150000)
        reject("invalid number of audit areas");

    areas->centers = temporary(area(w, h), sizeof(Point));
    GEOSContextHandle_t g = GEOS_init_r();
    GEOSGeometry *outline = NULL;

    for (int i = 0; i < camera->n; i++) {
        GEOSCoordSequence *seq = GEOSCoordSeq_create_r(g, 5, 2);

        for (unsigned j = 0; j < 5; j++) {
            Point p = film_corner(camera->sheet + i, (int)j % 4);

            GEOSCoordSeq_setXY_r(g, seq, j, p.x, p.y);
        }

        GEOSGeometry *ring = GEOSGeom_createLinearRing_r(g, seq);
        GEOSGeometry *p = GEOSGeom_createPolygon_r(g, ring, NULL, 0);

        if (!outline)
            outline = p;
        else {
            GEOSGeometry *merged = GEOSUnion_r(g, outline, p);

            GEOSGeom_destroy_r(g, outline);
            GEOSGeom_destroy_r(g, p);
            outline = merged;
        }
    }

    bool ok = outline != NULL;

    for (int j = 0; j < h && ok; j++)
        for (int i = 0; i < w && ok; i++) {
            double dx = (box.right - box.left) / w, dy = (box.bottom - box.top) / h;
            Point p = pt(box.left + (i + .5) * dx, box.top + (j + .5) * dy);
            if (camera->n > 1) {
                GEOSGeometry *cell = GEOSGeom_createRectangle_r(g, p.x - dx / 2, p.y - dy / 2,
                                                                p.x + dx / 2, p.y + dy / 2);
                GEOSGeometry *part = GEOSIntersection_r(g, outline, cell);
                GEOSGeom_destroy_r(g, cell);
                double size = 0;
                ok = part && GEOSArea_r(g, part, &size) != 0;
                if (ok && size > 0) {
                    GEOSGeometry *mid = GEOSGetCentroid_r(g, part);
                    ok = mid && GEOSGeomGetX_r(g, mid, &p.x) != 0 && GEOSGeomGetY_r(g, mid, &p.y) != 0;
                    if (mid)
                        GEOSGeom_destroy_r(g, mid);
                }

                if (part)
                    GEOSGeom_destroy_r(g, part);

                if (!ok || size <= 0)
                    continue;
            }

            areas->centers[areas->n++] = pt(p.x * f->scale.x, p.y * f->scale.y);
        }

    if (outline)
        GEOSGeom_destroy_r(g, outline);

    GEOS_finish_r(g);
    if (!ok || !areas->n)
        reject("cannot divide exposure");
}

// Map sensor edges back to the working plane. Invert the displacement
// only after the first fit, while the camera has a single bounded grid.
static Bounds projected_bounds(const Camera *c) {
    Bounds extent = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    int samples = c->grid.v || c->curve > 0 ? 32 : 1;

    for (int i = 0; i < c->n; i++)
        for (int j = 0; j < 4; j++) {
            Point start = film_corner(c->sheet + i, j), end = film_corner(c->sheet + i, (j + 1) % 4);

            for (int k = 0; k < samples; k++) {
                Point raw = add(start, mul(sub(end, start), (double)k / samples));
                Point q = mul(out_of_view(c, film_view(c, raw)), 4);

                if (!isfinite(q.x) || !isfinite(q.y))
                    reject("cannot locate exposure");

                if (c->grid.v) {
                    Point target = sub(q, pt(.5, .5));

                    for (int pass = 0; pass < 24; pass++) {
                        Point next = sub(target, sample_grid(&c->grid, q));
                        if (length(sub(next, q)) < 1.e-5)
                            break;

                        q = next;
                    }

                    if (length(sub(camera_point(c, q), target)) > .001)
                        reject("cannot invert exposure edge");
                }

                include(&extent, q);
            }
        }

    return extent;
}

Point aperture_origin(const Frame *f) {
    Bounds b = projected_bounds(&f->camera);
    Point p = f->origin;

    if (b.left < p.x || b.right > p.x + f->w)
        p.x = nearbyint((b.left + b.right - f->w) / (2 * 144.)) * 144;

    if (b.top < p.y || b.bottom > p.y + f->h)
        p.y = nearbyint((b.top + b.bottom - f->h) / (2 * 144.)) * 144;

    return p;
}

void model_bounds(Frame *f, Bounds box) {
    Bounds extent = projected_bounds(&f->camera);

    f->origin = pt(floor((extent.left - 350) / 144) * 144, floor((extent.top - 350) / 144) * 144);
    double width = ceil((extent.right - f->origin.x + 350) / 24) * 24,
           height = ceil((extent.bottom - f->origin.y + 350) / 24) * 24;

    if (!(width > 0 && height > 0 && width * height < 80000000. * 144))
        reject("invalid exposure extent");

    f->w = (int)width;
    f->h = (int)height;
}

// Long scanner strips include a black surround with reference dots and
// lettering. Find the continuous exposed band in each vertical swath.
// Calibrate the camera from median edges in the joined coordinate system.
// The original per-sheet bounds still control rendering and coverage.
Bounds exposed_band(const Camera *camera, Bounds *covered) {
    Bounds raw = *covered;
    int capacity = 0, used = 0, borders = 0;

    for (int j = 0; j < camera->n; j++)
        capacity += camera->sheet[j].w / 1024 + 2;

    double *upper = temporary(capacity, sizeof(double)), *lower = temporary(capacity, sizeof(double));

    for (int i = 0; i < camera->n; i++) {
        const Sheet *s = camera->sheet + i;
        Rect b = s->clip;
        int w = b.right - b.left;

        if (w < 512 || s->h < 512)
            return raw;

        Image preview = read_sheet(s, (Rect){b.left, 0, b.right, s->h}, w / 8, s->h / 8);
        Matrix back = inverse(s->transform);
        double dx = (double)w / preview.w, dy = (double)s->h / preview.h;
        int minrun = imax(2, preview.h / 200);

        for (int col = 0; col < preview.w; col += 128) {
            int n = imin(128, preview.w - col), first = 0, after = preview.h;

            if (n < 16)
                continue;

            int dark = 0;

            for (int y = preview.h / 2; y >= 0; y--) {
                int count = 0;

                for (int k = 0; k < n; k++)
                    count += *at(preview, col + k, y) <= 10;

                dark = count * 2 >= n ? dark + 1 : 0;
                if (dark >= minrun) {
                    first = y + 1;
                    break;
                }
            }

            dark = 0;

            for (int y = preview.h / 2; y < preview.h; y++) {
                int count = 0;

                for (int k = 0; k < n; k++)
                    count += *at(preview, col + k, y) <= 10;

                dark = count * 2 >= n ? dark + 1 : 0;
                if (dark >= minrun) {
                    after = y;
                    break;
                }
            }

            // Dark water, night or a scanner margin hides the band here.
            // The other swaths still measure it.
            if (first > preview.h / 4 || after < 3 * preview.h / 4)
                continue;

            if (first * dy - b.top >= minrun * dy || b.bottom - after * dy >= minrun * dy)
                borders++;

            double x = b.left + (col + .5 * n) * dx;

            upper[used] = project(back, pt(x, fmax(b.top, first * dy))).y;
            lower[used] = project(back, pt(x, fmin(b.bottom, after * dy))).y;
            used++;
        }

        discard(preview.p);
    }

    if (!used)
        return raw;

    double top = percentile(upper, used, .5), bottom = percentile(lower, used, .5);
    double height = raw.bottom - raw.top;

    discard(upper);
    discard(lower);
    // Edges closer than the shortest dark run are the same edges.
    if (top >= bottom || height - (bottom - top) <= camera->sheet->h / 200.)
        return raw;

    raw.top = fmax(raw.top, top);
    raw.bottom = fmin(raw.bottom, bottom);

    // One loosely trimmed sheet must not change the camera scale. A median
    // can still cut into real imagery when seams are skewed, so the checks
    // cover every sheet unless most swaths show a border inside the clips.
    if (2 * borders > used)
        *covered = raw;

    return raw;
}

void locate(Frame *f, Areas *areas) {
    Camera *c = &f->camera;

    join_sheets(c);
    if (c->n > 1)
        trim_ends(c);

    Bounds covered = film_extent(c), box = covered;

    initial_model(f, box);
    if (f->panorama) {
        void *mark = checkpoint();

        box = exposed_band(c, &covered);
        rewind_work(mark);
        initial_model(f, box);
        log_line("Optical gate %.1f to %.1f", box.top, box.bottom);
    }

    if (!f->panorama) {
        for (int i = 0; i < c->n; i++) {
            Sheet *s = c->sheet + i;

            if (imin(s->w, s->h) < 512)
                continue;

            Rect whole = {0, 0, s->w, s->h};
            Image im = read_sheet(s, whole, s->w / 4, s->h / 4);

            s->clip = gate_bounds(im, s->w, s->h, s->clip);
            discard(im.p);
        }

        covered = box = film_extent(c);
        initial_model(f, box);
    }

    scan_areas(f, covered, areas);
    if (f->panorama) {
        double focal = panoramic_optics(f->film).focal;
        double full_width = fmax(box.right - box.left, 2 * c->theta * focal * c->sheet[0].dots_per_m);
        double side = atan((2 * into_view(c, c->nadir).x / c->span.x - 1) * tan(c->theta));

        log_line("%s sweeps %.1f degrees, centred %.1f degrees from the nadir", f->film->id,
                 c->theta * 360 / M_PI, fabs(side) * 180 / M_PI);

        find_strip(f, box, full_width);
        double ratio = (box.right - box.left) / full_width;

        // A sweep shorter than the focal length gives little leverage on
        // camera tilt. Unless the whole strip already fixed the view, use
        // denser controls throughout its refinement.
        f->narrow = !f->strip.n && 2 * atan(f->steepest) * ratio < 1;
        f->scale.x *= ratio;

        for (int i = 0; i < areas->n; i++)
            areas->centers[i].x *= ratio;
    }

    model_bounds(f, box);
    if (!f->panorama && imin(f->w, f->h) > 7200)
        align_overview(f);

    f->extent = (Bounds){f->origin.x, f->origin.y, f->origin.x + f->w, f->origin.y + f->h};
    log_line("%s footprint %dx%d with %d areas", f->film->id, f->w, f->h, areas->n);
}
