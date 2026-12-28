#pragma once
#include "maps.h"

// Standard deviation of the native road filter in metres.
#define ROAD_SIGMA 1.5

// The darkest pixel of a picture. Zero is no picture at all.
#define BLACK .001f

enum { PATCH = 24, SIDE = 21, BINS = 441, CENTER = 220, GAP = 12 };

enum { MAX_RASTER_PIXELS = 600000000 };

typedef struct {
    int w, h;
    float *p;
} Image;

typedef struct {
    Point p, d;
} Match;

typedef struct {
    int n, cap;
    Match *a;
} Matches;

typedef struct {
    double left, top, right, bottom;
} Bounds;

typedef struct {
    Camera camera;
    const Film *film;
    Matrix ground, plane;
    Point scale;
    int w, h;
    Point origin, anchor;
    Bounds core, extent;
    double parallax; // One over the altitude of the camera, in the units of the span.
    double steepest; // The largest shift of a point on the ground per metre of height.
    Point tilt;      // The direction of the camera that a fit is held to.
    bool panorama, aimed, held, guided, narrow, blind, partial;
    Image reference, detail, road_evidence;
    struct FilmWindow **windows;
    Image *sheets;
    double *trust;
    bool reduced, refine_drift, rugged, shadows;
    Matches controls;
    Matches strip; // Motion measured along the whole strip, on a wide lattice.
} Frame;

static inline bool tilted_sweep(const Frame *f) {
    return f->panorama && !f->narrow && f->camera.camera.v[1] != 0;
}

// A sweep recentred on its exposure also keeps an earlier grid as its base.
static inline bool terrain_fitted(const Frame *f) {
    return !f->panorama && f->camera.base.v;
}

typedef struct {
    int w, h, patch, reach;
    int spacing; // Distance between patch centres in units of a 240 m block.
    float *values;
    Point *origins;
} Costs;

typedef struct {
    Point *observed, *offset; // The offset is in metres, east and north.
    double *err;
    bool *good;
} Observations;

typedef struct {
    int count;
    Point *p, *xy;
    float *score; // Votes of 10 m pixels for shifts of 10 m.
    float *fine;  // Votes of both pixel sizes for shifts of 5 m.
    Observations pass[2];
} Evidence;

typedef struct {
    int n;
    Point *centers;
} Areas;

typedef struct {
    int i;
    double distance;
} Neighbour;
typedef struct Tree Tree;

typedef struct {
    int n;
    int *ids;
} Indices;
typedef struct RoadData RoadData;
typedef struct RoadTest RoadTest;

bool attempt(void (*fn)(void *), void *context);
bool survive(void (*fn)(void *), void *context);
_Noreturn void reject(const char *format, ...) __attribute__((format(printf, 1, 2)));
_Noreturn void abandon(const char *cause);

bool scan_stopped(void);
void parallel_for(int n, void (*run)(int, void *), void *ctx);
void *temporary(size_t count, size_t width);
void *scratch_array(size_t count, size_t width);
void discard(void *ptr);
void *checkpoint(void);
void rewind_work(void *point);
void rewind_keeping(void *point, void *data);
void add_match(Matches *m, Point p, Point d);
double percentile(double *values, int n, double fraction);
void quantiles(double *values, int n, double out[3]);
void fit_linear(const double *terms, const double *rhs, const double *weight, int n, int inputs,
                int outputs, double *coeff);
Tree *tree_build(const Point *p, int n);
int nearest(const Tree *tree, Point query, int n, Neighbour *out);
Indices around(const Tree *tree, Point query, double radius);
Grid new_grid(int w, int h, Point origin, double spacing);
void check_shape(const Grid *g, bool local);
void fit_grid(Grid *g, Point *offsets);
void update_grid(Grid *g, const Point *delta);
Point *smooth_motion(const Matches *matches, const Grid *grid, double radius);

static inline Point xy_at(const Frame *f, int x, int y, double pitch) {
    return add(f->origin, pt((x + .5) * pitch - .5, (y + .5) * pitch - .5));
}

static inline Point sensor(const Frame *f, Point xy) {
    Point p = scan_point(&f->camera, xy);

    return pt(p.x * f->scale.x, p.y * f->scale.y);
}

static inline float *at(Image a, int x, int y) {
    return a.p + (size_t)y * a.w + x;
}

static inline size_t count_pixels(Image a) {
    return area(a.w, a.h);
}

static inline bool reserved(int x, int y) {
    return (x / 2 * 37 + y / 2 * 19) % 3 == 0;
}

Image image(int w, int h);
// Expand a weight map, optionally applying it to high - low and adding base.
void blend_levels(Image weights, Image out, Image base, Image low, Image high);
Image resize(Image source, int w, int h);
Image reduce_image(Image source, int factor);
float linear(Image a, double x, double y);
float sample(Image a, double x, double y);
void gaussian_rows(const float *source, int stride, Image out, double sigma, int size, bool zero);
void gaussian(Image a, Image dst, double sigma, int size, bool outside_zero);
void box_sum(const float *p, float *q, int w, int r);
void box_mean(Image tmp, double *totals, float *q, int y, int h, int size);
void box_filter(Image a, Image dst, int size);
void normal_filter(double *out, const double *src, int n, double sigma);
Image warp_image(Image source, Matrix map, int w, int h);
Image esri(const Frame *frame, double pitch);
void tile_quadrant(const unsigned char *parent, int x, int y, unsigned char *out);

typedef struct Client Client;

typedef struct {
    int z, x, y;
    double since; // When the tile was first needed, in seconds.
    const atomic_bool *cancelled;
} Wanted;

Client *take_client(void);
void return_client(Client *c);
int retry_delay(int failures, int64_t requested, double elapsed);
long request_tile(Client *c, const char *url, Wanted t, unsigned char *gray);
const char *tile_outage(long esri, long eox);

typedef struct {
    sqlite3 *db;
    sqlite3_stmt *find, *insert;
} TileCache;

typedef enum { WORLD_IMAGERY, SENTINEL } TileSource;

// Zoom levels end at 22, so each coordinate fits into 22 bits.
static inline int64_t tile_key(TileSource source, int z, int x, int y) {
    return ((int64_t)source << 52) | ((int64_t)z << 44) | ((int64_t)x << 22) | y;
}

void open_tile_cache(TileCache *cache, const char *path);
void close_tile_cache(TileCache *cache);
size_t read_cached_tile(TileCache *cache, int64_t key, unsigned char *data, size_t capacity);
void cache_tile(TileCache *cache, int64_t key, const unsigned char *data, size_t size);
void match_aperture(Image map, double ratio);
void free_windows(struct FilmWindow *window);
Image render(const Frame *frame, double pitch, bool training);
Image develop(const Frame *frame, double pitch, bool training, bool *exposed);
Image visible_ground(const Frame *frame, Image *coarse);
Point terrain_tile(Point location);
Image elevation(const Frame *frame, int gap);
Image terrain_cells(Image source);
Grid terrain_field(const Frame *f, Image z, int gap, const double camera[11], const double center[3]);
Grid terrain_camera(const Frame *f, Matches pairs, Image heights, Image z);
void refit_camera(Frame *f);
Image read_sheet(const Sheet *s, Rect box, int w, int h);
void join_sheets(Camera *camera);
void sheet_order(const Camera *c, int *order, bool fill);
void locate(Frame *frame, Areas *areas);
bool underexposed(Image film);
void match_contrast(Image film, Image reference, int block);
void recover_shadows(Image im, double pitch);
bool needs_finer_reference(Image map);
int training_step(const Frame *f);
bool consistent_contours(Matches fine, Matches anchors);
void start_window(Frame *f, bool first);
void fit_window(Frame *frame, bool first);
void refine(Frame *frame, Point *streets);
void refine_exposure(Frame *frame, Point *delta);
void guided_exposure(Frame *frame, Point *delta);
void refine_skew(Frame *frame, Point *delta);
void settle_drift(Frame *frame, Point *delta);
bool resolves_contours(const Frame *frame);
void halve_shifts(const float *scores, float *out);
Point edge_trend(const Matches *samples, const Tree *tree, Point p, Point motion, double radius);
void refine_roads(Frame *frame, Point *delta);
void refine_ridges(Frame *frame, Point *delta);

void match_template(Image a, Image b, Image result, int channels);
Matches patches(Image target, Image source, int stride, double support, int radius);
void correlation_fft(float *scores, const float *film, const float *target, int w, int h,
                     const int *positions, int n, int patch, int reach, int channels);

typedef enum { BASIC, NARROW, WIDE, PRECISE, FINE, CONTOUR, CORNER, BROAD, MEDIUM, GATHERED } Descriptor;

Costs correlate(Image target, Image film, int pitch, Descriptor mode, bool held, int reach);
Costs gathered_scores(Image target, Image film);
Costs shaded_patches(Costs grid, Image map, int zoom);

typedef struct {
    float *symmetric, *corners;
} DetailScores;

void blend_scores(Costs c, Image target, Image film, Descriptor mode, float keep, float add_weight,
                  DetailScores *details);
Costs joint_scores(Costs base, DetailScores detail);
Costs measure(Image target, Image film, int pitch, bool held, DetailScores *details);
Costs rescore(Costs grid, Image target, Image film, Descriptor mode);
void free_costs(Costs *costs);
Matches shifts(Image film, Image target, const Costs *costs, double sigma, bool adaptive, float **peaks);
Matches consistent_drift(const Costs *c);
Image optical_resolution(Image film, Image reference, int spacing, Image *softness);
void verify_map(const Frame *f, Frame *windows, int count, Areas areas, Map *result, RoadData *roads);
RoadData *roads(const Frame *frame);
Point *road_motion(Frame *frame, RoadData *roads, bool fine);
void final_exposure(Frame *frame, Point *delta);
void constrain_lines(Frame *frame, RoadData *roads, const Point *prior);
void keep_roads(Frame *frame, RoadData *roads, Point *drift);
void place_lines(const Frame *frame, RoadData *roads);
void road_scores(RoadTest *test, Scores *s);

typedef struct Matcher Matcher;
Matcher *new_matcher(int w, int h, int channels);
void matcher_set(Matcher *m, const float *src, int pitch, size_t plane);
void matcher_scores(Matcher *m, const float *source, int w, int h, int pitch, size_t plane, float *out,
                    bool normalized);
void close_matcher(Matcher *m);

enum Model { SIMILARITY = 2, AFFINE = 3, HOMOGRAPHY = 4 };

int robust_fit(Matches matches, enum Model kind, double tolerance, int iterations, Matrix *result,
               bool *mask);
int camera_plane(Matches pairs, double tolerance, Matrix *result, bool *mask);

enum Subject { GROUND, FILM, FAINT_FILM };

Matches landmarks(Image a, Image b, enum Subject subject);

typedef struct {
    Image detail, mask;
} Texture;

Texture filter_texture(Image source, int block, bool multiscale);
Image texture_band(Texture source, int step);

Matrix resize_map(int w, int h, int out_w, int out_h);
void align_overview(Frame *f);
void model_bounds(Frame *f, Bounds box);
Point aperture_origin(const Frame *f);
Point locate_nadir(Frame *f);

int match_strip(Frame *f, Bounds box, double width, int factor, Image film, Image target, Point pad);

// A place for the strip, and how well it fits.
typedef struct {
    Camera camera;
    Point anchor;
    double score, distance;
    int first;   // The first of its sections.
    bool inside; // All of it lies in the searched area.
} Position;

bool place_strip(Frame *f, Bounds box, double width, int factor, const Image film[2], const Image map[2],
                 Point pad, Position part[2]);
void find_strip(Frame *f, Bounds box, double full_width);
int overview_factor(Bounds box, double span);
Bounds film_extent(const Camera *c);
Bounds exposed_band(const Camera *camera, Bounds *covered);

typedef struct {
    Point d;
    float peak, separation;
    bool ok;
} Shift;

float patch_focus(Image a, int x, int y);
float *quality_weights(Image film, Image target, const Costs *c, const bool *use);
float *reliability(const Costs *c, const bool *use, const float *quality);
Shift *estimate(const Costs *c, const bool *use, double sigma, const float *reliable, bool powered,
                int half, const Shift *prior);
Shift locate_peak(const float *values, double support, double effective, bool powered);
void confirm_peaks(const Costs *c, const bool *use, Shift *chosen, bool residual);
bool *training_mask(const Costs *c);
void smooth_coverage(Image source, Image dest, double sigma);

void calibrate_sweep(Frame *f, Point *observed);
bool uneven_terrain(Image heights, double steepest);
void coarse(Frame *f, Image film, Image target, bool first);
void fit_view(Frame *f, const Match *points, const double *trust, int n, double empty);
double curve_support(Matches ties, double rate, double x, double reach);
double refine_strip(Frame *f, const Image map[3], const Image photo[3]);
void confirm_place(const Frame *f, const Image map[3], const Image photo[3]);
void relief(Frame *f, Matches matches, float *scores, Point *motion);
void fit_parallax(const Frame *f, Grid terrain, Matches matches, const float *scores, Point *motion);
void terrain_motion(Grid *grid, Matches patches_here, int step);
Matches local_pose(const Frame *f, Image target, Image film, Matrix *pose);

typedef struct {
    int *index; // The block of each match.
    Tree *places;
} Located;

Evidence new_evidence(size_t capacity);
void image_checks(const Frame *f, const Tree *controls, Evidence groups[3], Matches streets[2]);
bool area_shift(const Evidence *e, const Indices *group, Point *value);
double informed_radius(const Evidence *e, const Tree *blocks, Point center, double *noise);
bool sides_agree(const Evidence *e, const Tree *blocks, Point center);
Located locate_matches(const Evidence *e, int pass);
bool measurable(const Evidence *e, Tree *const *blocks, const Located found[2][3], Point center);

double residual(const Frame *f, Point p, Point q);
Point displacement(const Frame *f, Point p, Point q);
int blank_margin(Image im, bool right);
int gutter_margin(Image im, bool right);
Rect exposure_rows(Image preview, Rect box);
Rect gate_bounds(Image im, int w, int h, Rect prior);
void orient_axes(Frame *f, Matches *ties);
void frame_axes(Frame *f);

typedef struct {
    int start, end;  // Pixels used for fitting.
    int first, past; // Pixels owned by this region.
    double offset;   // Nominal centre relative to the frame centre.
} FitSpan;

FitSpan *fit_axis(int size, int across, bool whole, int *count);
int disjoint_windows(const Frame *parts, int count);
