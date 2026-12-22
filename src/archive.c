#include "maps.h"
#include <archive.h>
#include <archive_entry.h>
#include <cpl_string.h>
#include <dirent.h>
#include <fcntl.h>
#include <gdal.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

static bool durable(const char *path) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW);

    if (fd < 0)
        return false;

    bool ok = fsync(fd) == 0;

    close(fd);

    return ok;
}

static bool raster_digest(GDALDatasetH ds, char hex[65]) {
    int w = GDALGetRasterXSize(ds), h = GDALGetRasterYSize(ds), bands = GDALGetRasterCount(ds);
    GDALDataType type = GDALGetRasterDataType(GDALGetRasterBand(ds, 1));
    size_t pitch = (size_t)w * bands * GDALGetDataTypeSizeBytes(type);

    if (!pitch)
        return false;

    int rows = imax(1, imin(2048, (int)((96 * 1024 * 1024) / pitch)));
    void *raw = allocate((size_t)rows, pitch);
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    bool ok = ctx && EVP_DigestInit_ex(ctx, EVP_sha256(), NULL) == 1;

    for (int y = 0; ok && y < h; y += rows) {
        int n = imin(rows, h - y);

        ok = GDALDatasetRasterIO(ds, GF_Read, 0, y, w, n, raw, w, n, type, bands, NULL, 0, 0, 0) ==
                 CE_None &&
             EVP_DigestUpdate(ctx, raw, pitch * n) == 1 && !atomic_load(&app.stop);
    }

    unsigned char result[EVP_MAX_MD_SIZE];
    unsigned int len = 0;

    ok = ok && EVP_DigestFinal_ex(ctx, result, &len) == 1 && len == 32;
    if (ok)
        for (unsigned i = 0; i < len; i++)
            snprintf(hex + i * 2, 3, "%02x", result[i]);

    EVP_MD_CTX_free(ctx);
    free(raw);

    return ok;
}

static Json *convert(const char *input, const char *path, const char *name) {
    static const char *const drivers[] = {"GTiff", NULL};
    GDALDatasetH src = GDALOpenEx(input, GDAL_OF_RASTER | GDAL_OF_READONLY, drivers, NULL, NULL);

    if (!src)
        return NULL;

    int w = GDALGetRasterXSize(src), h = GDALGetRasterYSize(src), n = GDALGetRasterCount(src);
    char hash[65], copy[65];
    Json *part = NULL;

    if ((n != 1 && n != 3 && n != 4) || w <= 0 || h <= 0 || area(w, h) > 40000000000ULL ||
        GDALGetMetadata(src, "SUBDATASETS"))
        goto cleanup;

    GDALDataType type = GDALGetRasterDataType(GDALGetRasterBand(src, 1));

    if (type != GDT_Byte && type != GDT_UInt16)
        goto cleanup;

    for (int i = 1; i < n; i++)
        if (GDALGetRasterDataType(GDALGetRasterBand(src, i + 1)) != type)
            goto cleanup;

    if (!raster_digest(src, hash))
        goto cleanup;

    char **options = NULL;
    const char *const opts[] = {"TILED=YES",        "BLOCKXSIZE=512", "BLOCKYSIZE=512",
                                "COMPRESS=ZSTD",    "ZSTD_LEVEL=6",   "PREDICTOR=2",
                                "BIGTIFF=IF_SAFER", "NUM_THREADS=3",  NULL};

    for (int i = 0; opts[i]; i++)
        options = CSLAddString(options, opts[i]);

    GDALDatasetH dst = GDALCreateCopy(GDALGetDriverByName("GTiff"), path, src, 1, options, NULL, NULL);

    CSLDestroy(options);
    if (!dst)
        goto cleanup;

    int factors[16], levels = 0;

    for (int f = 4; f <= 2048 && imax(w, h) / f >= 200; f *= 2)
        factors[levels++] = f;

    bool ok =
        !levels || GDALBuildOverviews(dst, "AVERAGE", levels, factors, 0, NULL, NULL, NULL) == CE_None;

    if (GDALClose(dst) != CE_None || !ok)
        goto cleanup;

    dst = GDALOpen(path, GA_ReadOnly);
    if (!dst)
        goto cleanup;

    ok = GDALGetRasterXSize(dst) == w && GDALGetRasterYSize(dst) == h && GDALGetRasterCount(dst) == n &&
         raster_digest(dst, copy) && !strcmp(hash, copy);
    GDALClose(dst);
    struct stat st;

    if (!ok || stat(path, &st) || !durable(path))
        goto cleanup;

    part = json_object_new_object();
    json_object_object_add(part, "name", json_object_new_string(name));
    json_object_object_add(part, "w", json_object_new_int(w));
    json_object_object_add(part, "h", json_object_new_int(h));
    json_object_object_add(part, "bands", json_object_new_int(n));
    json_object_object_add(part, "bytes", json_object_new_int64(st.st_size));
    json_object_object_add(part, "sha256", json_object_new_string(hash));
    json_object_object_add(part, "dtype", json_object_new_string(type == GDT_Byte ? "uint8" : "uint16"));
    Json *tags = json_object_new_object();
    const char *const keys[] = {"TIFFTAG_XRESOLUTION", "TIFFTAG_YRESOLUTION", "TIFFTAG_RESOLUTIONUNIT",
                                NULL};

    for (int j = 0; keys[j]; j++) {
        const char *tag = GDALGetMetadataItem(src, keys[j], NULL);

        if (tag)
            json_object_object_add(tags, keys[j], json_object_new_string(tag));
    }

    json_object_object_add(part, "tags", tags);
cleanup:
    GDALClose(src);

    return part;
}

static bool extract(const char *path, const char *dir, Json *parts, Json *aux) {
    struct archive *in = archive_read_new();

    archive_read_support_filter_all(in);
    archive_read_support_format_tar(in);
    archive_read_support_format_zip(in);
    if (archive_read_open_filename(in, path, 1024 * 1024) != ARCHIVE_OK) {
        archive_read_free(in);

        return false;
    }

    int seen = 0, rc = 0;
    int64_t bytes = 0;
    struct archive_entry *entry = NULL;

    while ((rc = archive_read_next_header(in, &entry)) == ARCHIVE_OK) {
        if (archive_entry_filetype(entry) == AE_IFDIR)
            continue;

        const char *name = archive_entry_pathname(entry);
        int64_t len = archive_entry_size(entry);

        if (++seen > MAX_SHEETS || !name || strlen(name) > 155 ||
            archive_entry_filetype(entry) != AE_IFREG || archive_entry_hardlink(entry) || len < 0 ||
            len > 105000000000LL - bytes)
            break;

        bytes += len;
        const char *suffix = strrchr(name, '.');
        bool tif = suffix && (!strcasecmp(suffix, ".tif") || !strcasecmp(suffix, ".tiff"));

        if (!tif && len > 100000000)
            break;

        char member[128], file[48], final[128];

        if (tif)
            copy_text(file, sizeof file, "source.tif");
        else
            snprintf(file, sizeof file, "aux%zu.bin", json_object_array_length(aux));

        snprintf(member, sizeof member, "%s/%s", dir, file);
        int fd = open(member, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600);

        if (fd < 0)
            break;

        struct stat st;
        bool saved =
            archive_read_data_into_fd(in, fd) == ARCHIVE_OK && !fstat(fd, &st) && st.st_size == len;

        if (!tif && fsync(fd))
            saved = false;

        close(fd);
        if (!saved || atomic_load(&app.stop))
            break;

        if (tif) {
            snprintf(final, sizeof final, "%s/%zu.tif", dir, json_object_array_length(parts));
            Json *obj = convert(member, final, name);

            unlink(member);
            if (!obj)
                break;

            json_object_array_add(parts, obj);
        } else {
            Json *obj = json_object_new_object();

            json_object_object_add(obj, "original", json_object_new_string(name));
            json_object_object_add(obj, "file", json_object_new_string(file));
            json_object_array_add(aux, obj);
        }
    }

    bool result =
        rc == ARCHIVE_EOF && archive_read_close(in) == ARCHIVE_OK && json_object_array_length(parts) > 0;

    archive_read_free(in);

    return result;
}

static void remove_temp(const char *name) {
    DIR *dir = opendir(name);

    if (!dir)
        return;

    struct dirent *file;
    int fd = dirfd(dir);

    while (fd >= 0 && (file = readdir(dir)))
        if (file->d_name[0] != '.')
            unlinkat(fd, file->d_name, 0);

    closedir(dir);
    rmdir(name);
}

static bool unpack(const Film *film, const char *archive, const char *dest) {
    char digest[65], dir[] = "scratch/scan.XXXXXX", name[128];
    struct stat st;

    if (stat(archive, &st) || st.st_size != film->bytes || !file_hash(archive, EVP_sha256(), digest) ||
        !mkdtemp(dir))
        return false;

    Json *root = json_object_new_object(), *parts = json_object_new_array(),
         *aux = json_object_new_array();

    json_object_object_add(root, "id", json_object_new_string(film->id));
    json_object_object_add(root, "parts", parts);
    json_object_object_add(root, "aux", aux);
    json_object_object_add(root, "sourceSHA256", json_object_new_string(digest));
    json_object_object_add(root, "sourceBytes", json_object_new_int64(film->bytes));
    unsigned char magic[2];
    FILE *in = fopen(archive, "rb");
    bool plain =
        in && fread(magic, 1, 2, in) == 2 && (!memcmp(magic, "II", 2) || !memcmp(magic, "MM", 2));

    if (in)
        fclose(in);

    bool ok = false;

    if (plain) {
        char original[64];

        snprintf(original, sizeof original, "%s.tif", film->id);
        snprintf(name, sizeof name, "%s/0.tif", dir);
        Json *p = convert(archive, name, original);

        if (p) {
            json_object_array_add(parts, p);
            ok = true;
        }
    } else
        ok = extract(archive, dir, parts, aux);

    snprintf(name, sizeof name, "%s/index.json", dir);
    if (ok) {
        json_object_object_add(root, "verified", json_object_new_boolean(1));
        ok = json_object_to_file(name, root) == 0 && durable(name) && durable(dir) && !rename(dir, dest);
    }

    json_object_put(root);
    if (!ok)
        remove_temp(dir);
    else if (durable("store"))
        unlink(archive);

    return ok;
}

static int coordinate(Json *clip, size_t i) {
    return json_object_get_int(json_object_array_get_idx(clip, i));
}

bool prepare(Film *film, Camera *c) {
    if (!valid_id(film->id))
        return false;

    char dir[80], path[124], archive[96];
    struct stat st;

    snprintf(dir, sizeof dir, "store/%s", film->id);
    snprintf(path, sizeof path, "%s/index.json", dir);
    snprintf(archive, sizeof archive, "scans/%s.archive", film->id);
    if (stat(dir, &st) && !unpack(film, archive, dir))
        return false;

    Json *index = json_object_from_file(path);
    Json *list = get(index, "parts");
    bool ok = index && !strcmp(film->id, string_field(index, "id")) &&
              json_object_get_boolean(get(index, "verified")) &&
              json_object_is_type(list, json_type_array) && json_object_array_length(list) > 0 &&
              json_object_array_length(list) <= MAX_SHEETS;

    if (ok) {
        c->n = (int)json_object_array_length(list);
        c->sheet = allocate((size_t)c->n, sizeof(Sheet));

        for (int j = 0; j < c->n; j++) {
            Sheet *sheet = c->sheet + j;
            Json *p = json_object_array_get_idx(list, (size_t)j);

            snprintf(sheet->path, sizeof sheet->path, "%s/%d.tif", dir, j);
            sheet->w = json_object_get_int(get(p, "w"));
            sheet->h = json_object_get_int(get(p, "h"));
            if (sheet->w <= 0 || sheet->h <= 0 || area(sheet->w, sheet->h) > 40000000000ULL ||
                !copy_text(sheet->name, sizeof sheet->name, string_field(p, "name")) ||
                stat(sheet->path, &st) || st.st_size != json_object_get_int64(get(p, "bytes"))) {
                ok = false;
                break;
            }

            sheet->transform = identity();
            Json *clip = get(p, "clip");

            if (json_object_is_type(clip, json_type_array) && json_object_array_length(clip) == 4) {
                sheet->clip =
                    (Rect){imax(0, coordinate(clip, 0)), imax(0, coordinate(clip, 1)),
                           imin(sheet->w, coordinate(clip, 2)), imin(sheet->h, coordinate(clip, 3))};
            } else {
                sheet->clip = (Rect){0, 0, sheet->w, sheet->h};
            }

            if (sheet->clip.left >= sheet->clip.right || sheet->clip.top >= sheet->clip.bottom) {
                ok = false;
                break;
            }

            Json *tags = get(p, "tags");

            sheet->dots_per_m = json_object_get_double(get(tags, "TIFFTAG_XRESOLUTION")) /
                                (*string_field(tags, "TIFFTAG_RESOLUTIONUNIT") == '2' ? .0254 : .01);
        }
    }

    json_object_put(index);

    return ok;
}
