#pragma once
#include "vision.h"
#include <geos_c.h>

enum { LANE = 121, WIDE_LANE = 281, SLICES = 25 };

enum { AREA_RADIUS = 2100 };

typedef struct {
    int64_t key;
    Point center, normal;
    Point path[SLICES];
    bool hidden; // The reference picture shows no clear road here.
} Section;

struct RoadData {
    int n, capacity;
    Section *section;
};

typedef struct {
    float line[LANE];
    float rows[3][WIDE_LANE];
} Profile;

typedef struct {
    Section *way;
    int sheet;
    double margin;
    Profile *profile;
} Observation;

typedef struct {
    int n, measured;
    Observation *obs;
} Readings;

Readings native_profiles(const Frame *f, RoadData *data, bool training);
Profile *map_views(const Frame *f, const RoadData *data);
void move_lines(const Frame *f, RoadData *data, const Profile *views);
RoadTest *survey(const Frame *frame, Readings raw, const Matches *optical, const Tree *ground);
void filter_rows(const float *src, float *out, int rows, int n, double sigma);

typedef struct {
    const Section *way;
    const Profile *view;
    double optical, offset, mean, deviation, relative;
    double axis, strength, runner, edge, depth, width;
    bool paired, median, single, selected, resolved;
} Reading;

typedef struct {
    double prediction[2], margin[2], parallel, spread;
    int ways;
} Prediction;

int integer_order(const void *a, const void *b);
void road_centers(Reading *samples, int n, Tree *tree);
void choose_lane(Reading *samples, int n, Tree *tree);

// The film shows a road clearly where it is this much stronger than its surroundings.
#define CLEAR_ROAD 12

struct RoadTest {
    int n, valid;
    int64_t *way;
    Point *world, *sensor, *normal;
    double *error;
    bool *shown; // The section lies on visible ground.
    bool *clear; // The film shows the road clearly.
    Tree *image_index, *world_index;
    double scores[3];
};

double place_overlap(GEOSContextHandle_t g, const GEOSGeometry *poly, const GEOSGeometry *frame,
                     Camera *camera, Point *middle);

// Errors in metres, compared with the accuracy limits.
typedef struct {
    int n;
    double median, p80;
    bool within;
} Accuracy;

// Verification covers the whole film. The first miss names the reason, and
// each settlement counts once even if both passes reject it.
typedef struct {
    char reason[256];
    bool *place;
    int places, bad_places;
} Misses;

Accuracy accuracy(double *values, int n);
Accuracy road_accuracy(const RoadTest *test, int *ids, int n);
void miss(Misses *m, const char *format, ...) __attribute__((format(printf, 2, 3)));
bool check_streets(const RoadTest *test, Point center, Accuracy *errors);

// Positions on the film: areas that the image measures, areas with visible
// ground, and the blocks that show it.
typedef struct {
    const Tree *measured, *seen, *blocks;
} Ground;

void check_places(const Frame *frame, Map *map, const RoadTest *test, const Ground *ground,
                  Scores *scores, int phase, Misses *misses);
