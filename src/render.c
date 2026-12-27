#include "vision.h"
#include <gdal.h>
#include <gdalwarper.h>
#include <ogr_srs_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// The source rectangle must match exactly. GDAL can round a fractional
// window differently from the corresponding crop of a larger reduction.
typedef struct FilmWindow {
    struct FilmWindow *previous;
    const Sheet *sheet;
    double x, y, w, h;
    int width, height;
    size_t used;
    bool wide;
    uint16_t data[];
} FilmWindow;

void free_windows(FilmWindow *window) {
    while (window) {
        FilmWindow *previous = window->previous;

        free(window);
        window = previous;
    }
}

static void unpack(Image a, const FilmWindow *window) {
    size_t n = count_pixels(a);

    if (!window->wide) {
        const unsigned char *p = (const unsigned char *)window->data;

        for (size_t i = 0; i < n; i++)
            a.p[i] = p[i];
    } else {
        for (size_t i = 0; i < n; i++)
            a.p[i] = (float)window->data[i] / 257.f;
    }
}

// Store only exact integer samples, before the camera-dependent blur.
static void remember(FilmWindow **windows, Image a, const Sheet *s, double x, double y, double w,
                     double h, bool wide) {
    size_t used = *windows ? (*windows)->used : 0;
    size_t n = count_pixels(a);
    size_t bytes = sizeof(FilmWindow) + n * (wide ? 2 : 1);

    // Bound each worker's extra memory. Larger reads still use GDAL directly.
    if (used + bytes > 512 * 1024 * 1024)
        return;

    FilmWindow *window = malloc(bytes);

    if (!window)
        return;

    *window = (FilmWindow){*windows, s, x, y, w, h, a.w, a.h, used + bytes, wide};
    unsigned char *narrow = (unsigned char *)window->data;
    int changed = 0;
#pragma omp simd reduction(| : changed)

    for (size_t i = 0; i < n; i++) {
        if (wide) {
            window->data[i] = (uint16_t)a.p[i];
            changed |= (float)window->data[i] != a.p[i];
        } else {
            narrow[i] = (unsigned char)a.p[i];
            changed |= (float)narrow[i] != a.p[i];
        }
    }

    if (changed)
        free(window);
    else
        *windows = window;
}

static void read_pixels(FilmWindow **windows, Image a, const Sheet *s, double x, double y, double w,
                        double h) {
    int out_w = a.w, out_h = a.h;

    if (out_w >= w)
        windows = NULL;

    for (const FilmWindow *p = windows ? *windows : NULL; p; p = p->previous)
        if (p->sheet == s && p->width == out_w && p->height == out_h && p->x == x && p->y == y &&
            p->w == w && p->h == h) {
            unpack(a, p);

            return;
        }

    GDALDatasetH ds = GDALOpenShared(s->path, GA_ReadOnly);

    if (!ds)
        reject("cannot open %s", s->name);

    GDALRasterBandH band = GDALGetRasterBand(ds, 1);
    GDALRasterIOExtraArg args;

    INIT_RASTERIO_EXTRA_ARG(args);
    args.bFloatingPointWindowValidity = 1;
    args.dfXOff = x;
    args.dfYOff = y;
    args.dfXSize = w;
    args.dfYSize = h;
    args.eResampleAlg = GRIORA_Average;
    int left = (int)floor(x), top = (int)floor(y);
    bool ok = band && GDALGetRasterXSize(ds) == s->w && GDALGetRasterYSize(ds) == s->h &&
              GDALRasterIOEx(band, GF_Read, left, top, imin(s->w - left, imax((int)lrint(w), 1)),
                             imin(s->h - top, imax((int)lrint(h), 1)), a.p, out_w, out_h, GDT_Float32, 0,
                             0, &args) == CE_None;
    GDALDataType type = band ? GDALGetRasterDataType(band) : GDT_Unknown;

    GDALClose(ds);
    if (!ok)
        reject("failed to read film pixels");

    if (windows && (type == GDT_Byte || type == GDT_UInt16))
        remember(windows, a, s, x, y, w, h, type == GDT_UInt16);

    if (type == GDT_UInt16)
        for (size_t i = 0; i < count_pixels(a); i++)
            a.p[i] /= 257.f;
}

static Image read_window(FilmWindow **windows, const Sheet *s, double x, double y, double w, double h,
                         int out_w, int out_h, double sigma) {
    Image a = image(out_w, out_h);

    read_pixels(windows, a, s, x, y, w, h);

    if (sigma > .1)
        gaussian(a, a, sigma, 0, false);

    return a;
}

Image read_sheet(const Sheet *sheet, Rect box, int w, int h) {
    return read_window(NULL, sheet, box.left, box.top, box.right - box.left, box.bottom - box.top, w, h,
                       0);
}

static void points_for_tile(const Frame *f, double pitch, int x, int y, int w, int h, bool training,
                            Point *coords) {
    Point start = xy_at(f, x, y, pitch);

    int workers = parallelism();

    if (!training) {
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)

        for (int j = 0; j < h; j++)
            camera_row(&f->camera, add(start, pt(0, pitch * j)), pitch, w, coords + j * w);

        return;
    }

    // Sample a quarter of each mesh interval. Both validation passes use
    // the original full lattice, without this training interpolation.
    int stride = (int)lrint(3 / pitch);
    Point p = add(f->origin, pt(x * pitch - 3, y * pitch - 3));
    Grid g = new_grid(w / stride + 3, h / stride + 3, p, 3);

    for (int j = 0; j < g.h; j++)
        camera_row(&f->camera, add(p, pt(0, 3 * j)), 3, g.w, g.v + j * g.w);

#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)

    for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++)
            coords[j * w + i] = sample_grid(&g, add(start, pt(pitch * i, pitch * j)));

    discard(g.v);
}

static Bounds extent(const Point *points, int n) {
    double left = INFINITY, right = -INFINITY, top = INFINITY, bottom = -INFINITY;

#pragma omp simd reduction(min : left, top) reduction(max : right, bottom)

    for (int i = 0; i < n; i++) {
        Point a = points[i];

        left = a.x < left ? a.x : left;
        right = a.x > right ? a.x : right;
        top = a.y < top ? a.y : top;
        bottom = a.y > bottom ? a.y : bottom;
    }

    return (Bounds){left, top, right, bottom};
}

// An affine sheet reaches its extreme coordinates at the four corners.
// Each tile can omit sheets that cannot contain any of its sample points.
static bool intersects(const Sheet *s, Bounds b) {
    const double *m = s->transform.v;

    if (m[6] != 0 || m[7] != 0 || m[8] != 1)
        return true;

    Rect r = s->clip;
    unsigned outside = 15;

    for (int j = 0; j < 4; j++) {
        Point p = project(s->transform, pt(j & 1 ? b.right : b.left, j & 2 ? b.bottom : b.top));

        outside &=
            (p.x < r.left) | ((p.x >= r.right) << 1) | ((p.y < r.top) << 2) | ((p.y >= r.bottom) << 3);
    }

    return outside == 0;
}

// Integrate light over the sampling footprint in quantized shadows.
// Keep unexposed pixels at zero and taper to the original intensities
// by the fourth grey level.
static void shadow_detail(Image photo) {
    Image power = image(photo.w, photo.h);

    for (size_t i = 0; i < count_pixels(photo); i++)
        power.p[i] = photo.p[i] * photo.p[i];

    gaussian(power, power, .75, 0, false);

    for (size_t i = 0; i < count_pixels(photo); i++) {
        float v = photo.p[i];

        if (v <= BLACK || v >= 4.f)
            continue;

        float square = v * v, relative = square / 16.f;
        float energy = fminf(16.f, power.p[i]);

        photo.p[i] = sqrtf(square + (energy - square) * (1.f - relative * relative));
    }

    discard(power.p);
}

// Estimate how much of the surrounding negative is quantized to the first
// two bits using the training grid. Do not amplify well-exposed fields when
// just a small part of the window lies in deep shadow.
void recover_shadows(Image im, double pitch) {
    void *mark = checkpoint();
    int size = (int)lrint(PATCH / pitch);
    int w = im.w / size, h = im.h / size;

    if (w < 1 || h < 1)
        return;

    Image dark = image(w, h), valid = image(w, h);

    for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++) {
            if (reserved(i, j))
                continue;

            int count = 0, low = 0;

            for (int k = 0; k < size; k++) {
                const float *row = at(im, i * size, j * size + k);

                for (int u = 0; u < size; u++) {
                    count += row[u] > BLACK;
                    low += row[u] > BLACK && row[u] < 4;
                }
            }

            *at(dark, i, j) = (float)low;
            *at(valid, i, j) = (float)count;
        }

    gaussian(valid, valid, 3.4, 0, true);
    gaussian(dark, dark, 3.4, 0, true);

    // Convert the mean number of quantized samples per profile to the
    // probability of at least one hit under a Poisson model.
    for (size_t i = 0; i < count_pixels(dark); i++)
        dark.p[i] = -expm1f(-(float)size * dark.p[i] / fmaxf(1.f, valid.p[i]));

    // The Anscombe transform stabilizes low photon counts. Preserve the
    // scanner black level, missing pixels and the white endpoint.
    const float zero = sqrtf(.375f);
    const float scale = 254.f / (sqrtf(254.f + .375f) - zero);
    Image tone = image(im.w, im.h);

    for (size_t j = 0; j < count_pixels(im); j++) {
        float v = im.p[j];

        tone.p[j] = v <= 1.f ? v : 1.f + scale * (sqrtf(v - 1.f + .375f) - zero);
    }

    blend_levels(dark, im, im, im, tone);
    rewind_work(mark);
}

// The gate is straight, and the edge of the picture weaves around it by up to
// one part in twenty-five of its height. Black film that close may be border.
static bool near_edge(const double *gate, Point p) {
    double rim = (gate[3] - gate[1]) / 20;

    return p.x < gate[0] + rim || p.x > gate[2] - rim || p.y < gate[1] + rim || p.y > gate[3] - rim;
}

// Zero means that a pixel lies outside the picture: beyond the crop of every
// sheet or in the black border. Black film further inside is picture as well
// and stays just above zero.
// Report whether any part of the frame lies on the exposed film.
Image develop(const Frame *f, double pitch, bool training, bool *exposed) {
    int w = (int)ceil(f->w / pitch), h = (int)ceil(f->h / pitch);
    Image out = image(w, h);
    void *start = checkpoint();

    enum { BLOCK = 768 };

    const Camera *cam = &f->camera;
    const double *gate = cam->bounds;
    Point mid = xy_at(f, w / 2, h / 2, pitch);
    Point p = scan_point(cam, mid), p1 = scan_point(cam, add(mid, pt(pitch, 0))),
          p2 = scan_point(cam, add(mid, pt(0, pitch)));
    Image *full = temporary((size_t)cam->n, sizeof(Image));
    Point *points = temporary(BLOCK * BLOCK, sizeof(Point)),
          *local = temporary(BLOCK * BLOCK, sizeof(Point));
    bool have = false;
    int order[MAX_SHEETS];

    sheet_order(cam, order, true);

    for (int y = 0; y < h; y += BLOCK)
        for (int x = 0; x < w; x += BLOCK) {
            if (scan_stopped())
                reject("stopped");

            int width = imin(w - x, BLOCK), height = imin(h - y, BLOCK);
            points_for_tile(f, pitch, x, y, width, height, training, points);
            int incomplete = width * height;
            Bounds tile = {0};

            if (cam->n > 1)
                tile = extent(points, incomplete);

            for (int index = 0; index < cam->n && incomplete; index++) {
                int piece = order[index];
                const Sheet *s = cam->sheet + piece;
                if (cam->n > 1 && !intersects(s, tile))
                    continue;

                Rect clip = s->clip;
                int div = imax(1, (int)lrint(5 * pitch * s->h / (cam->span.y * 40)));
                int sw = imax(1, (int)lrint((double)s->w / div)),
                    sh = imax(1, (int)lrint((double)s->h / div));
                double sx = (double)sw / s->w, sy = (double)sh / s->h;
                Point origin = project(s->transform, p);
                Point a = sub(project(s->transform, p1), origin),
                      b = sub(project(s->transform, p2), origin);
                double sigma = .5 * sqrt(fmax(0., fabs((a.x * b.y - a.y * b.x) * sx * sy) - 1));
                double l = sw, t = sh, r = -1, bottom = -1;

                for (int i = 0; i < width * height; i++) {
                    Point u = project(s->transform, points[i]);
                    if (u.x < clip.left || u.x >= clip.right || u.y < clip.top || u.y >= clip.bottom) {
                        local[i].x = -2;
                        continue;
                    }

                    Point q = local[i] = pt((u.x + .5) * sx - .5, (u.y + .5) * sy - .5);
                    l = q.x < l ? q.x : l;
                    r = q.x > r ? q.x : r;
                    t = q.y < t ? q.y : t;
                    bottom = q.y > bottom ? q.y : bottom;
                }

                if (l > r || t > bottom)
                    continue;

                Image patch;
                int x0 = 0, y0 = 0;
                bool entire = area(sw, sh) <= 64000000 && imax(sw, sh) < 32767;
                if (entire) {
                    if (!full[piece].p) {
                        Image saved = f->sheets ? f->sheets[piece] : (Image){0};
                        if (saved.w != sw || saved.h != sh)
                            full[piece] = read_window(f->windows, s, 0, 0, s->w, s->h, sw, sh, sigma);
                        else if (sigma > .1) {
                            full[piece] = image(sw, sh);
                            gaussian(saved, full[piece], sigma, 0, false);
                        } else
                            full[piece] = saved;
                    }

                    patch = full[piece];
                } else {
                    int halo = 2 + (int)ceil(4 * sigma);
                    x0 = imax(0, (int)floor(l) - halo);
                    y0 = imax(0, (int)floor(t) - halo);
                    int dx = imin(sw, (int)ceil(r) + halo + 1) - x0,
                        dy = imin(sh, (int)ceil(bottom) + halo + 1) - y0;
                    if (dx <= 0 || dy <= 0 || area(dx, dy) > 450000000)
                        reject("invalid film sampling window");

                    patch =
                        read_window(f->windows, s, x0 / sx, y0 / sy, dx / sx, dy / sy, dx, dy, sigma);
                }

                for (int j = 0; j < height; j++)
                    for (int i = 0; i < width; i++) {
                        Point q = local[j * width + i];
                        float *v = at(out, x + i, y + j);
                        if (*v > BLACK || q.x == -2)
                            continue;

                        // Where this sheet is black, the next one may show more.
                        float seen = sample(patch, q.x - x0, q.y - y0);

                        if (seen > 1)
                            have = true;
                        else if (seen < BLACK && !near_edge(gate, points[j * width + i]))
                            seen = BLACK;

                        *v = seen;
                        if (*v > BLACK)
                            incomplete--;
                    }

                if (!entire)
                    discard(patch.p);
            }
        }

    rewind_work(start);
    if (f->shadows && pitch <= 1.)
        shadow_detail(out);

    if (f->rugged && f->shadows && pitch <= 1.)
        recover_shadows(out, pitch);

    *exposed = have;

    return out;
}

Image render(const Frame *f, double pitch, bool training) {
    bool exposed = false;
    Image out = develop(f, pitch, training, &exposed);

    if (!exposed)
        reject("no photograph in projected frame");

    return out;
}

// Copernicus samples are points on a geographic grid. Tiles include
// the north and west samples and end half a sample past the last point.
Point terrain_tile(Point location) {
    double north = floor(location.y - .5 / 3600);
    int width = north < 50   ? 3600
                : north < 60 ? 2400
                : north < 70 ? 1800
                : north < 80 ? 1200
                : north < 85 ? 720
                             : 360;

    return pt(floor(location.x + .5 / width), north);
}

Image elevation(const Frame *f, int gap) {
    int w = (f->w + gap - 1) / gap + 2, h = (f->h + gap - 1) / gap + 2;
    Image out = image(w, h);
    Point start = project(f->ground, sub(f->origin, pt(gap * .5, gap * .5)));
    const double *m = f->ground.v;
    double transform[6] = {start.x, m[0] * gap, m[1] * gap, start.y, m[3] * gap, m[4] * gap};
    Bounds box = {180, 90, -180, -90};

    for (int i = 0; i < 4; i++) {
        Point p =
            lonlat(project(f->ground, add(f->origin, pt(i & 1 ? w * gap : 0, i & 2 ? h * gap : 0))));

        box.left = fmin(box.left, p.x);
        box.right = fmax(box.right, p.x);
        box.top = fmin(box.top, p.y);
        box.bottom = fmax(box.bottom, p.y);
    }

    GDALDatasetH dst = GDALCreate(GDALGetDriverByName("MEM"), "", w, h, 1, GDT_Float32, NULL);

    if (!dst)
        reject("cannot allocate terrain");

    GDALRasterBandH band = GDALGetRasterBand(dst, 1);
    bool ok = GDALSetProjection(dst, "EPSG:3857") == CE_None &&
              GDALSetGeoTransform(dst, transform) == CE_None && GDALFillRaster(band, NAN, 0) == CE_None;

    int south = (int)terrain_tile(pt(box.left, box.top)).y;

    for (int n = south; n <= floor(box.bottom) && ok; n++) {
        int east = (int)terrain_tile(pt(box.right, n + .5)).x;

        for (int e = (int)floor(box.left); e <= east && ok; e++) {
            char name[64], path[224];

            snprintf(name, sizeof name, "Copernicus_DSM_COG_10_N%02d_00_E%03d_00_DEM", n, e);
            snprintf(path, sizeof path, "data/elevation/%s.tif", name);
            bool remote = access(path, R_OK) != 0;

            if (remote) {
                if (ocean_tile(n, e))
                    continue;

                // The fitted exposure can extend beyond the catalogue
                // footprint. Read the same GLO-30 raster at the edge.
                snprintf(path, sizeof path,
                         "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/%s/%s.tif", name, name);
            }

            GDALDatasetH src = GDALOpen(path, GA_ReadOnly);

            if (!src) {
                // The bounding rectangle also contains points outside
                // the scan. Check every requested sample below.
                if (remote)
                    continue;

                ok = false;
                break;
            }

            ok = GDALReprojectImage(src, NULL, dst, NULL, GRA_Bilinear, 0, .125, NULL, NULL, NULL) ==
                 CE_None;
            GDALClose(src);
        }
    }

    if (ok)
        ok = GDALRasterIO(band, GF_Read, 0, 0, w, h, out.p, w, h, GDT_Float32, 0, 0) == CE_None;

    GDALClose(dst);
    if (!ok)
        reject("cannot reproject terrain");

    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float *z = at(out, x, y);
            if (isnan(*z)) {
                Point p = add(f->origin, pt(x * gap, y * gap));
                Point tile = terrain_tile(lonlat(project(f->ground, p)));
                if (ocean_tile((int)tile.y, (int)tile.x))
                    *z = 0;
            }

            if (!(fabs(*z) < 9000)) {
                Point p = lonlat(project(f->ground, add(f->origin, pt(x * gap, y * gap))));
                reject("missing elevation data at %.6f,%.6f", p.x, p.y);
            }
        }

    return out;
}
