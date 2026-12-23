#pragma once
#include "vision.h"
#include <geos_c.h>

enum { LANE = 121, WIDE_LANE = 281, SLICES = 25 };

enum { AREA_RADIUS = 2100 };

typedef struct {
    int64_t key;
    Point center, normal;
    Point path[SLICES];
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
RoadTest *survey(const Frame *frame, Readings raw, const Matches *optical);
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

void road_centers(Reading *samples, int n, Tree *tree);
void choose_lane(Reading *samples, int n, Tree *tree);

struct RoadTest {
    int n, valid;
    Point *world, *sensor, *normal;
    double *error;
    Tree *image_index, *world_index;
    double scores[3];
};

double place_overlap(GEOSContextHandle_t g, const GEOSGeometry *poly, const GEOSGeometry *frame,
                     Camera *camera);
void limits(double *values, int n, const char *where, Point center);
