#include "maps.h"
#include <gdal.h>
#include <png.h>
#include <stdlib.h>

enum { STEP = 16, SIDE = TILE / STEP + 1 };

typedef struct {
    unsigned char gray, alpha;
} Pixel;

static void draw(const Sheet *s, const Point *grid, Pixel *pixels, float *priority) {
    Point mesh[SIDE * SIDE];
    double l = s->w, t = s->h, r = 0, b = 0;

    for (int i = 0; i < SIDE * SIDE; i++) {
        Point p = mesh[i] = project(s->transform, grid[i]);

        if (!isfinite(p.x) || !isfinite(p.y))
            return;

        l = fmin(l, p.x - 4);
        t = fmin(t, p.y - 4);
        r = fmax(r, p.x + 4);
        b = fmax(b, p.y + 4);
    }

    l = fmax(s->clip.left, floor(l));
    t = fmax(s->clip.top, floor(t));
    r = fmin(s->clip.right, ceil(r));
    b = fmin(s->clip.bottom, ceil(b));
    if (l >= r || t >= b)
        return;

    GDALDatasetH ds = GDALOpen(s->path, GA_ReadOnly);

    if (!ds)
        return;

    GDALRasterBandH band = GDALGetRasterBand(ds, 1);
    double scale = fmax(r - l, b - t) / TILE;
    int level = 1;

    for (int i = 0; i < GDALGetOverviewCount(band); i++) {
        int factor = (int)lround((double)s->w / GDALGetRasterBandXSize(GDALGetOverview(band, i)));

        if (factor <= scale)
            level = imax(level, factor);
    }

    int x0 = imax(0, (int)(floor(l / level) - 2) * level);
    int y0 = imax(0, (int)(floor(t / level) - 2) * level);
    int w = imin(s->w, (int)(ceil(r / level) + 2) * level) - x0;
    int h = imin(s->h, (int)(ceil(b / level) + 2) * level) - y0;
    double divisor = fmax(level, scale / 2.25);
    int tw = imax(1, (int)lrint(w / divisor)), th = imax(1, (int)lrint(h / divisor));
    unsigned short *raw = allocate(area(tw, th), sizeof *raw);
    int div = GDALGetRasterDataType(band) == GDT_UInt16 ? 257 : 1;
    CPLErr result = GDALRasterIO(band, GF_Read, x0, y0, w, h, raw, tw, th, GDT_UInt16, 0, 0);

    GDALClose(ds);
    if (result != CE_None || w <= 0 || h <= 0) {
        free(raw);

        return;
    }

    for (int y = 0; y < TILE; y++)
        for (int x = 0; x < TILE; x++) {
            int j = (y / STEP) * SIDE + x / STEP;
            double u = (x % STEP + .5) / STEP, v = (y % STEP + .5) / STEP;
            Point a = add(mul(mesh[j], 1 - u), mul(mesh[j + 1], u));
            Point c = add(mul(mesh[j + SIDE], 1 - u), mul(mesh[j + SIDE + 1], u));
            Point p = add(mul(a, 1 - v), mul(c, v));
            double qx = nearbyint(((p.x - x0 + .5) * tw / w - .5) * 32) / 32;
            double qy = nearbyint(((p.y - y0 + .5) * th / h - .5) * 32) / 32;
            if (qx < 0 || qy < 0 || qx >= tw - 1 || qy >= th - 1)
                continue;

            double col = (qx + .5) * w / tw + x0 - .5, row = (qy + .5) * h / th + y0 - .5;
            double weight = fmin(col - s->clip.left, s->clip.right - col) / s->w;
            int dst = y * TILE + x;
            if (col < s->clip.left || col >= s->clip.right - 1 || row < s->clip.top ||
                row >= s->clip.bottom - 1 || weight <= priority[dst])
                continue;

            int offset = (int)qy * tw + (int)qx;
            const unsigned short *line = raw + offset;
            double dx = qx - floor(qx), dy = qy - floor(qy);
            double top = (1 - dx) * (line[0] / div) + dx * (line[1] / div);
            double bottom = (1 - dx) * (line[tw] / div) + dx * (line[tw + 1] / div);
            pixels[dst] = (Pixel){(unsigned char)lround(top * (1 - dy) + bottom * dy), 255};
            priority[dst] = (float)weight;
        }

    free(raw);
}

unsigned char *map_tile(const Camera *camera, int zoom, int x, int y, size_t *length_out) {
    if (zoom < 0 || zoom > 22 || x < 0 || y < 0 || x >= (1 << zoom) || y >= (1 << zoom))
        return NULL;

    double size = 2 * WORLD / ((double)TILE * (1 << zoom));
    Point grid[SIDE * SIDE];

    for (int j = 0; j < SIDE; j++)
        for (int i = 0; i < SIDE; i++)
            grid[SIDE * j + i] = negative(
                camera, pt(-WORLD + size * (x * TILE + i * STEP), WORLD - size * (y * TILE + j * STEP)));

    Pixel *pixels = allocate(TILE * TILE, sizeof *pixels);
    float *weight = allocate(TILE * TILE, sizeof *weight);

    for (int i = 0; i < TILE * TILE; i++)
        weight[i] = -1;

    for (int i = 0; i < camera->n; i++)
        draw(camera->sheet + i, grid, pixels, weight);

    free(weight);
    png_image image = {.version = PNG_IMAGE_VERSION,
                       .width = TILE,
                       .height = TILE,
                       .format = PNG_FORMAT_GA,
                       .flags = PNG_IMAGE_FLAG_FAST};
    size_t bytes = PNG_IMAGE_PNG_SIZE_MAX(image);
    unsigned char *out = allocate(bytes, 1);

    if (!png_image_write_to_memory(&image, out, &bytes, 0, pixels, 0, NULL)) {
        free(out);
        out = NULL;
    }

    png_image_free(&image);
    free(pixels);
    *length_out = bytes;

    return out;
}
