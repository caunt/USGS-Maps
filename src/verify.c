#include "road.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void miss(Misses *m, const char *format, ...) {
    if (*m->reason)
        return;

    va_list args;

    va_start(args, format);
    vsnprintf(m->reason, sizeof m->reason, format, args);
    va_end(args);
}

static int max_index(const double *a) {
    int k = 0;

    for (int i = 1; i < BINS; i++)
        if (a[i] > a[k])
            k = i;

    return k;
}

// The highest point of a score surface in pixels, between the shifts if the
// surface curves enough to tell.
static Point peak_position(const double *mean) {
    int peak = max_index(mean), x = peak % SIDE, y = peak / SIDE;
    Point value = pt(x - 10, y - 10);

    if (x > 0 && x < SIDE - 1 && y > 0 && y < SIDE - 1) {
        const double *m = mean + peak;
        double a = 2 * m[0] - m[-1] - m[1], b = 2 * m[0] - m[-SIDE] - m[SIDE];
        double c = .25 * (m[1 - SIDE] + m[SIDE - 1] - m[-1 - SIDE] - m[SIDE + 1]);

        if (.5 * (a + b - hypot(a - b, 2 * c)) > .0001) {
            double det = a * b - c * c, dx = .5 * (m[1] - m[-1]), dy = .5 * (m[SIDE] - m[-SIDE]);
            Point q = pt((b * dx - c * dy) / det, (a * dy - c * dx) / det);

            if (fabs(q.x) < .9 && fabs(q.y) < .9)
                value = add(value, q);
        }
    }

    return value;
}

// Split the held-out squares of 480 m like the fields of a chess board.
static int half_of(Point block) {
    return ((int)floor(block.x / (2 * PATCH)) + (int)floor(block.y / (2 * PATCH))) & 1;
}

// Each block takes its position from the votes of a wide surrounding. Half
// the difference between two halves of these votes without a common held-out
// square is the noise of that position. Where the ground has changed too
// much, it exceeds the limit of 5 m, and the area says nothing about its
// place. The surrounding and the circle of the area then grow together until
// it does. Return 0 if it never does, and the noise of the area in metres.
double informed_radius(const Evidence *e, const Tree *blocks, Point center, double *noise) {
    double radius = AREA_RADIUS, found = 0;

    *noise = INFINITY;

    for (int step = 0; step <= 8 && found == 0; step++, radius *= M_SQRT2) {
        // The same weights as in the broadest estimate of a block.
        double sigma = 12 * PATCH * 10 * radius / AREA_RADIUS;
        Indices near = around(blocks, center, 2.5 * sigma);
        double *mean = temporary(2 * BINS, sizeof(double));
        int n[2] = {0};

        for (int i = 0; i < near.n; i++) {
            Point p = e->xy[near.ids[i]];
            int side = half_of(p);
            const float *s = e->score + (size_t)near.ids[i] * BINS;
            double weight = exp(-.5 * len2(sub(e->p[near.ids[i]], center)) / (sigma * sigma));

            for (int j = 0; j < BINS; j++)
                mean[side * BINS + j] += weight * s[j];

            n[side]++;
        }

        double distance = INFINITY;

        if (n[0] >= 5 && n[1] >= 5)
            distance = length(sub(peak_position(mean), peak_position(mean + BINS)));

        if (!step)
            *noise = 10 * distance / 2;

        if (distance <= 1)
            found = radius;

        discard(mean);
        discard(near.ids);
    }

    return found;
}

// The places where an area may lie, in metres from the present one, and the
// votes of its blocks for them. The blocks fall into two halves without a
// common held-out square, like the fields of a chess board.
typedef struct {
    int blocks, places;
    const int *half;
    float *votes; // One row of places for every block.
    Point *at;
} Ballot;

// How clearly the blocks of one half, or all if it is negative, prefer a
// place to every place within a limit: the least mean gain in standard
// errors. Both places see the same blocks, so what one block adds to every
// place cancels out. Two places side by side share nearly all their votes,
// and then a tiny gain of one over the other looks clear. It says nothing
// unless the places further away lose as clearly.
static double preference(const Ballot *b, int half, int there, double limit) {
    double least = INFINITY;

    for (int here = 0; here < b->places; here++) {
        if (length(b->at[here]) > limit)
            continue;

        double sum = 0, power = 0;
        int n = 0;

        for (int i = 0; i < b->blocks; i++) {
            if (half >= 0 && b->half[i] != half)
                continue;

            const float *row = b->votes + (size_t)i * (size_t)b->places;
            double gain = row[there] - row[here];

            sum += gain;
            power += gain * gain;
            n++;
        }

        if (n < 5)
            return 0;

        double avg = sum / n;

        least = fmin(least, avg * sqrt(n) / fmax(1e-5, sqrt(fmax(0, power / n - avg * avg))));
    }

    return least;
}

// The best place beyond a limit by the votes of one half, or of all blocks if
// it is negative.
static int best_beyond(const Ballot *b, int half, double limit) {
    double *sum = temporary((size_t)b->places, sizeof(double));
    int best = -1;

    for (int i = 0; i < b->blocks; i++)
        for (int j = 0; j < b->places && (half < 0 || b->half[i] == half); j++)
            sum[j] += b->votes[(size_t)i * (size_t)b->places + (size_t)j];

    for (int j = 0; j < b->places; j++)
        if (length(b->at[j]) > limit && (best < 0 || sum[j] > sum[best]))
            best = j;

    discard(sum);

    return best;
}

// Does the area lie beyond a limit? All blocks together have to prefer the
// best place there clearly to every place within the limit, and so has each
// half. This counts in the scatter of the votes themselves and holds for
// votes of any kind. But chance has a best place too, and halves that name
// places far apart do not agree.
static bool elsewhere(const Ballot *b, double limit, Point *value) {
    int there = best_beyond(b, -1, limit);
    Point one = b->at[best_beyond(b, 0, limit)], other = b->at[best_beyond(b, 1, limit)];

    *value = b->at[there];

    return length(sub(one, other)) <= 20 && preference(b, -1, there, limit) > 2.25 &&
           preference(b, 0, there, limit) > 1 && preference(b, 1, there, limit) > 1;
}

// The position of a block rests on the votes of a wide surrounding, which
// hides an area that is off by itself. So its own blocks have to answer
// whether it lies more than 5 m away. The votes of both pixel sizes tell up
// to 50 m, in steps of 2.5 m close by and of 5 m further out. Beyond, only
// those of 10 m pixels reach.
bool area_shift(const Evidence *e, const Indices *group, Point *value) {
    enum { NEAR = 5 };

    int n = group->n;

    if (n < 10)
        return false;

    void *mark = checkpoint();
    int *half = temporary((size_t)n, sizeof(int));
    Ballot near = {n, 0, half, temporary((size_t)n * 2 * BINS, sizeof(float)),
                   temporary(2 * BINS, sizeof(Point))},
           wide = {n, BINS, half, temporary((size_t)n * BINS, sizeof(float)),
                   temporary(BINS, sizeof(Point))};
    int *source = temporary(2 * BINS, sizeof(int));

    for (int j = 0; j < BINS; j++) {
        Point step = pt(j % SIDE - 10, j / SIDE - 10);

        wide.at[j] = mul(step, 10);
        near.at[near.places] = mul(step, 2.5);
        source[near.places++] = j;
    }

    for (int j = 0; j < BINS; j++) {
        Point step = pt(j % SIDE - 10, j / SIDE - 10);

        if (fmax(fabs(step.x), fabs(step.y)) <= NEAR)
            continue;

        near.at[near.places] = mul(step, 5);
        source[near.places++] = BINS + j;
    }

    for (int i = 0; i < n; i++) {
        int block = group->ids[i];
        float votes[2 * BINS];

        half[i] = half_of(e->xy[block]);
        halve_shifts(e->fine + (size_t)block * BINS, votes);
        memcpy(votes + BINS, e->fine + (size_t)block * BINS, BINS * sizeof(float));
        memcpy(wide.votes + (size_t)i * BINS, e->score + (size_t)block * BINS, BINS * sizeof(float));

        for (int j = 0; j < near.places; j++)
            near.votes[(size_t)i * (size_t)near.places + (size_t)j] = votes[source[j]];
    }

    // From a place further out, the closer votes see only the slope.
    bool found = elsewhere(&wide, 50, value) || elsewhere(&near, 5, value);

    rewind_work(mark);

    return found;
}

// Can the ground of an area be matched? Then on three of its four sides the
// blocks find the place that the other three sides name: their own best place
// lies within 20 m of it, and they prefer it to the mean of all places by more
// than one standard error. Only their own scores count, not positions that
// lean on a wide surrounding. Waves and clouds hardly ever agree like that.
bool sides_agree(const Evidence *e, const Tree *blocks, Point center) {
    void *mark = checkpoint();
    Indices near = around(blocks, center, AREA_RADIUS);
    float *gain = temporary((size_t)near.n * BINS, sizeof(float));
    int *side = temporary((size_t)near.n, sizeof(int)), n[4] = {0}, agree = 0;
    double *sum = temporary(5 * BINS, sizeof(double)), *all = sum + 4 * BINS;

    for (int i = 0; i < near.n; i++) {
        Point p = sub(e->p[near.ids[i]], center);
        const float *row = e->score + (size_t)near.ids[i] * BINS;
        double mean = 0;

        side[i] = (p.x > 0) * 2 + (p.y > 0);
        n[side[i]]++;

        for (int j = 0; j < BINS; j++)
            mean += row[j] / (double)BINS;

        for (int j = 0; j < BINS; j++) {
            float value = gain[(size_t)i * BINS + j] = (float)(row[j] - mean);

            sum[side[i] * BINS + j] += value;
            all[j] += value;
        }
    }

    for (int k = 0; k < 4; k++) {
        if (n[k] < 5 || near.n - n[k] < 5)
            continue;

        double others[BINS], avg = 0, power = 0;

        for (int j = 0; j < BINS; j++)
            others[j] = all[j] - sum[k * BINS + j];

        int there = max_index(others), own = max_index(sum + k * BINS);

        for (int i = 0; i < near.n; i++)
            if (side[i] == k) {
                double value = gain[(size_t)i * BINS + there];

                avg += value / n[k];
                power += value * value / n[k];
            }

        double error = sqrt(fmax(0, power - avg * avg) / n[k]);

        agree +=
            hypot(own % SIDE - there % SIDE, own / SIDE - there / SIDE) <= 2 && avg > fmax(1e-6, error);
    }

    rewind_work(mark);

    return agree >= 3;
}

static bool image_support(const Observations *e, const int *valid, Indices region, Point center,
                          Accuracy *result) {
    int n = region.n;

    *result = (Accuracy){.within = true};
    if (!n)
        return false;

    double *errors = temporary((size_t)n, sizeof(double));
    double sx = 0, sy = 0, xx = 0, xy = 0, yy = 0, closest = INFINITY;
    unsigned quadrants = 0;

    for (int i = 0; i < n; i++) {
        int j = valid[region.ids[i]];
        Point p = sub(e->observed[j], center);

        quadrants |= 1U << ((p.x > 0) * 2 + (p.y > 0));
        sx += p.x;
        sy += p.y;
        xx += p.x * p.x;
        yy += p.y * p.y;
        xy += p.x * p.y;
        closest = fmin(closest, length(p));
        errors[i] = e->err[j];
    }

    xx -= sx * sx / n;
    yy -= sy * sy / n;
    xy -= sx * sy / n;
    bool spread =
        n >= 10 && closest <= 1500. && .5 * (xx + yy - hypot(xx - yy, 2 * xy)) / (n - 1) >= 300. * 300.;

    // The limits need a minimum of matches all around the centre.
    *result = accuracy(errors, n);
    result->within |= !spread;

    return spread && __builtin_popcount(quadrants) >= 3;
}

static int observations_in(const Evidence *e, int pass, int *index, Point *matches) {
    const Observations *data = e->pass + pass;
    int n = 0;

    for (int i = 0; i < e->count; i++)
        if (data->good[i]) {
            index[n] = i;
            matches[n++] = data->observed[i];
        }

    return n;
}

typedef struct {
    int n;
    Point *film, *map; // The same blocks on the film and on the map.
    const int *window;
    Tree *index;
} Blocks;

static void count_sides(const Blocks *blocks, Point center, int sides[4]) {
    Indices near = around(blocks->index, center, AREA_RADIUS);

    for (int i = 0; i < near.n; i++) {
        Point p = sub(blocks->film[near.ids[i]], center);

        sides[(p.x > 0) * 2 + (p.y > 0)]++;
    }

    discard(near.ids);
}

// The support rule needs ten matches on three sides of the centre, and only
// one block in three is held back for them. Ground is visible around an area
// if that is possible at all, and if on three sides a quarter of the film
// shows it. Where the film ends there is less of it to compare.
static bool ground_around(const Blocks *exposed, const Blocks *ground, Point center) {
    int film[4] = {0}, shown[4] = {0}, sides = 0, total = 0;

    count_sides(exposed, center, film);
    count_sides(ground, center, shown);

    for (int i = 0; i < 4; i++) {
        sides += shown[i] >= 3 && 4 * shown[i] >= film[i];
        total += shown[i];
    }

    return sides >= 3 && total >= 30;
}

// The matches of one check in one pass, by their place on the film.
Located locate_matches(const Evidence *e, int pass) {
    Point *matches = temporary((size_t)e->count, sizeof(Point));
    int *index = temporary((size_t)e->count, sizeof(int));

    return (Located){index, tree_build(matches, observations_in(e, pass, index, matches))};
}

// Does the image measure an area in all three checks of both passes?
bool measurable(const Evidence *e, Tree *const *blocks, const Located found[2][3], Point center) {
    void *mark = checkpoint();
    bool enough = true;

    for (int j = 0; j < 6 && enough; j++) {
        int pass = j / 3, check = j % 3;
        const Located *here = &found[pass][check];
        double noise, radius = informed_radius(e + check, blocks[check], center, &noise);
        Accuracy errors;

        enough = radius > 0 &&
                 image_support(&e[check].pass[pass], here->index,
                               around(here->places, center, fmax(radius, AREA_RADIUS)), center, &errors);
    }

    rewind_work(mark);

    return enough;
}

enum { RULES = 5 };

// The rules an area breaks, the errors behind the first of them, and the
// mean shift in each of the three checks.
typedef struct {
    const char *rule[RULES];
    Accuracy errors;
    Point shift[3];
    double radius; // The widest circle that a check needed.
    bool pictured; // The image measures the area in every check of a pass.
} AreaCheck;

static void break_rule(AreaCheck *area, const char *rule, Accuracy errors) {
    int i = 0;

    while (i < RULES && area->rule[i] && strcmp(area->rule[i], rule) != 0)
        i++;

    if (!area->rule[0])
        area->errors = errors;

    if (i < RULES)
        area->rule[i] = rule;
}

static void limit(Misses *misses, AreaCheck *area, const char *rule, Accuracy a, Point center) {
    if (a.within)
        return;

    miss(misses, "%s median %.3f m, p80 %.3f m (%d samples at %.0f,%.0f m)", rule, a.median, a.p80, a.n,
         center.x, center.y);
    break_rule(area, rule, a);
}

static void check_cells(const Frame *f, Areas areas, const bool *visible, const Evidence *e, int pass,
                        int group, const RoadTest *roads_data, Scores *scores, Misses *misses,
                        AreaCheck *checked) {
    const Observations *data = &e->pass[pass];
    void *mark = checkpoint();
    Point *matches = temporary((size_t)e->count, sizeof(Point));
    int *index = temporary((size_t)e->count, sizeof(int));
    double *errors = temporary((size_t)e->count, sizeof(double));
    int n = observations_in(e, pass, index, matches);

    for (int i = 0; i < n; i++)
        errors[i] = data->err[index[i]];

    if (n < 30)
        miss(misses, "insufficient verified landmarks");

    scores->image_count = n;
    if (n)
        quantiles(errors, n, scores->image);

    Tree *blocks = tree_build(e->p, e->count), *observations = tree_build(matches, n);

    for (int k = 0; k < areas.n; k++) {
        void *point = checkpoint();
        Point center = areas.centers[k], shift = {0};
        AreaCheck *area = checked + k;

        scores->cells++;
        // Grain and waves match the map by accident. Without ground they
        // can neither support an area nor speak against it.
        if (!visible[k])
            continue;

        double noise, radius = informed_radius(e, blocks, center, &noise);
        Indices nearby = around(observations, center, fmax(radius, AREA_RADIUS));
        Accuracy image, streets;
        bool picture = image_support(data, index, nearby, center, &image);
        bool road = check_streets(roads_data, center, &streets);

        for (int j = 0; j < nearby.n; j++)
            shift = add(shift, data->offset[index[nearby.ids[j]]]);

        area->shift[group] = nearby.n ? mul(shift, 1. / nearby.n) : pt(NAN, NAN);
        area->radius = fmax(area->radius, radius);
        area->pictured &= picture && radius > 0;
        if (radius == 0) {
            miss(misses, "%s area %d shows no information", f->film->id, k);
            break_rule(area, "no information", image);
        }

        limit(misses, area, "image area", image, center);
        if (radius > AREA_RADIUS) {
            // A shift of the area itself still counts beyond that noise.
            Accuracy alone;

            image_support(data, index, around(observations, center, AREA_RADIUS), center, &alone);
            alone.within = alone.n < 10 || alone.median <= 5 + noise;
            limit(misses, area, "image area", alone, center);
        }

        limit(misses, area, "road area", streets, center);

        if (!picture && !road) {
            miss(misses, "%s area %d lacks independent support", f->film->id, k);
            break_rule(area, "no support", image);
        }

        Indices patches_here = around(blocks, center, fmax(radius, AREA_RADIUS));
        Point motion = {0};

        if (area_shift(e, &patches_here, &motion)) {
            miss(misses, "%s area %d lies %.0f m away", f->film->id, k, length(motion));
            break_rule(area, "local image shift", image);
        }

        rewind_work(point);
    }

    rewind_work(mark);
}

// Blocks on the film, those that show at least coarse detail, and those that
// show ground.
enum { EXPOSED, COARSE, SHARP, KINDS };

typedef struct {
    Frame *part;
    Tree *controls;
    Evidence groups[3];
    Matches context[2], blocks[KINDS];
    size_t capacity;
    char failure[256];
} Sample;

// A block is compared over a range that reaches into its neighbours. At the
// edge of the exposure there is no film left to search.
static bool comparable(Image ground, int x, int y) {
    for (int j = y - 1; j <= y + 1; j++)
        for (int i = x - 1; i <= x + 1; i++)
            if (i < 0 || j < 0 || i >= ground.w || j >= ground.h || *at(ground, i, j) < 0)
                return false;

    return true;
}

// List the blocks that belong to this window, on the film and on the map.
static void list_blocks(Sample *w) {
    const Frame *part = w->part;
    Image coarse, ground = visible_ground(part, &coarse);

    for (int y = 0; y < ground.h; y++)
        for (int x = 0; x < ground.w; x++) {
            Point p = xy_at(part, x, y, PATCH);

            if (p.x < part->core.left || p.x >= part->core.right || p.y < part->core.top ||
                p.y >= part->core.bottom || !comparable(ground, x, y))
                continue;

            add_match(w->blocks + EXPOSED, sensor(part, p), p);
            if (*at(coarse, x, y) > 0)
                add_match(w->blocks + COARSE, sensor(part, p), p);

            if (*at(ground, x, y) > 0)
                add_match(w->blocks + SHARP, sensor(part, p), p);
        }

    discard(coarse.p);
    discard(ground.p);
}

static void measure_window(void *arg) {
    Sample *w = arg;

    bool reload = !w->part->reference.p;

    if (reload)
        w->part->reference = esri(w->part, 1.);

    if (resolves_contours(w->part))
        w->part->detail = esri(w->part, .5);

    image_checks(w->part, w->controls, w->groups, w->context);
    discard(w->part->detail.p);
    w->part->detail = (Image){0};

    if (reload) {
        discard(w->part->reference.p);
        w->part->reference = (Image){0};
    }
}

// A window without enough matches fails the film if it shows ground, but the
// other windows still get their checks.
static void sample_frame(int i, void *arg) {
    Sample *w = (Sample *)arg + i;
    bool reload = !w->part->reference.p;

    list_blocks(w);
    if (survive(measure_window, w))
        return;

    snprintf(w->failure, sizeof w->failure, "%s", failure_reason());
    w->part->detail = (Image){0};
    if (reload)
        w->part->reference.p = NULL;

    for (int j = 0; j < 3; j++)
        w->groups[j].count = 0;

    w->context[0].n = w->context[1].n = 0;
}

static Blocks join_blocks(const Sample *jobs, int count, int kind) {
    Blocks all = {0};

    for (int i = 0; i < count; i++)
        all.n += jobs[i].blocks[kind].n;

    int *window = temporary((size_t)all.n, sizeof(int)), n = 0;

    all.film = temporary((size_t)all.n, sizeof(Point));
    all.map = temporary((size_t)all.n, sizeof(Point));

    for (int i = 0; i < count; i++) {
        Matches m = jobs[i].blocks[kind];

        for (int j = 0; j < m.n; j++, n++) {
            all.film[n] = m.a[j].p;
            all.map[n] = m.a[j].d;
            window[n] = i;
        }
    }

    all.window = window;
    all.index = tree_build(all.film, all.n);

    return all;
}

static void gather(Evidence *all, const Evidence *s, size_t count) {
    size_t a = all->count, n = s->count;

    if (n > count)
        reject("verification capacity");

    memmove(all->p + a, s->p, n * sizeof(Point));
    memmove(all->xy + a, s->xy, n * sizeof(Point));
    memmove(all->score + a * BINS, s->score, n * BINS * sizeof(float));
    memmove(all->fine + a * BINS, s->fine, n * BINS * sizeof(float));

    for (int j = 0; j < 2; j++) {
        memmove(all->pass[j].good + a, s->pass[j].good, n * sizeof(bool));
        memmove(all->pass[j].err + a, s->pass[j].err, n * sizeof(double));
        memmove(all->pass[j].observed + a, s->pass[j].observed, n * sizeof(Point));
        memmove(all->pass[j].offset + a, s->pass[j].offset, n * sizeof(Point));
    }

    all->count += s->count;
}

typedef struct {
    const Frame *f;
    RoadData *lines;
    const Matches *context;
    const Tree *ground;
    Readings profiles;
    RoadTest *test;
} Survey;

static void read_profiles(void *arg) {
    Survey *s = arg;

    s->profiles = native_profiles(s->f, s->lines, false);
}

static void measure_roads(void *arg) {
    Survey *s = arg;

    s->test = survey(s->f, s->profiles, s->context, s->ground);
}

static void log_area(const Film *film, Point center, const AreaCheck *area) {
    char rules[128] = "";
    const Point *s = area->shift;

    for (int i = 0, n = 0; i < RULES && area->rule[i]; i++)
        n += snprintf(rules + n, sizeof rules - (size_t)n, "%s%s", i ? " + " : "", area->rule[i]);

    log_line("%s bad area at %.0f,%.0f m: %s, %d samples, median %.3f m, p80 %.3f m, "
             "shifts %.1f,%.1f %.1f,%.1f %.1f,%.1f m",
             film->id, center.x, center.y, rules, area->errors.n, area->errors.median, area->errors.p80,
             s[0].x, s[0].y, s[1].x, s[1].y, s[2].x, s[2].y);
}

// The centres of all visible areas, or of those that the image measures.
static Tree *area_tree(Areas areas, const bool *visible, const AreaCheck *checked) {
    Point *list = temporary((size_t)areas.n, sizeof(Point));
    int n = 0;

    for (int k = 0; k < areas.n; k++)
        if (visible[k] && (!checked || checked[k].pictured))
            list[n++] = areas.centers[k];

    return tree_build(list, n);
}

void verify_map(const Frame *f, Frame *windows, int count, Areas areas, Map *result, RoadData *lines) {
    size_t capacity = 0;
    int w = f->w / PATCH, h = f->h / PATCH;

    for (int i = 0; i < w; i++)
        for (int j = 0; j < h; j++)
            capacity += reserved(i, j);

    Point *positions = temporary((size_t)f->controls.n, sizeof(Point));

    for (int i = 0; i < f->controls.n; i++)
        positions[i] = f->controls.a[i].p;

    Tree *controls = tree_build(positions, f->controls.n);
    void *start = checkpoint();

    // Both passes use the final camera and the same held-out pixels. Prepare
    // the scores once per window, then estimate and check each pass separately.
    Matches context[2] = {0};
    Evidence evidence[3];

    for (int j = 0; j < 3; j++)
        evidence[j] = new_evidence(capacity);

    // A reserved centre belongs to exactly one core. Give each worker
    // disjoint storage, then compact valid observations in camera order.
    Sample *jobs = temporary(count, sizeof(Sample));
    size_t offset = 0;

    for (int i = 0; i < count; i++) {
        Sample *job = jobs + i;

        job->part = windows + i;
        job->controls = controls;
        Bounds core = job->part->core;

        for (int y = 0; y < job->part->h / PATCH; y++)
            for (int x = 0; x < job->part->w / PATCH; x++) {
                Point pos = add(job->part->origin, pt(x * PATCH + 11.5, y * PATCH + 11.5));
                if (pos.x >= core.left && pos.x < core.right && pos.y >= core.top && pos.y < core.bottom)
                    job->capacity += reserved(x, y);
            }

        if (offset + job->capacity > capacity)
            reject("invalid bounds");

        for (int j = 0; j < 3; j++) {
            Evidence *q = job->groups + j;

            *q = evidence[j];
            q->p += offset;
            q->xy += offset;
            q->score += offset * BINS;
            q->fine += offset * BINS;

            for (int pass = 0; pass < 2; pass++) {
                q->pass[pass].good += offset;
                q->pass[pass].observed += offset;
                q->pass[pass].offset += offset;
                q->pass[pass].err += offset;
            }
        }

        offset += job->capacity;
    }

    if (offset != capacity)
        reject("incomplete verification partition");

    Misses misses = {.place = temporary((size_t)app.nplaces, sizeof(bool))};
    AreaCheck *checked = temporary((size_t)areas.n, sizeof(AreaCheck));

    parallel_for(count, sample_frame, jobs);

    for (int i = 0; i < count; i++) {
        Sample *job = jobs + i;

        for (int j = 0; j < 3; j++)
            gather(evidence + j, job->groups + j, job->capacity);

        for (int pidx = 0; pidx < 2; pidx++) {
            Matches m = job->context[pidx];

            for (int j = 0; j < m.n; j++)
                add_match(context + pidx, m.a[j].p, m.a[j].d);
        }

        discard(windows[i].reference.p);
        windows[i].reference = (Image){0};
    }

    Blocks exposed = join_blocks(jobs, count, EXPOSED), coarse = join_blocks(jobs, count, COARSE),
           ground = join_blocks(jobs, count, SHARP);
    Tree *blocks[3];
    Located found[2][3];
    bool *visible = temporary((size_t)areas.n, sizeof(bool));
    int skipped = 0, unmatched = 0;

    for (int j = 0; j < 3; j++)
        blocks[j] = tree_build(evidence[j].p, evidence[j].count);

    for (int j = 0; j < 6; j++)
        found[j / 3][j % 3] = locate_matches(evidence + j % 3, j / 3);

    for (int k = 0; k < areas.n; k++) {
        Point center = areas.centers[k];
        Neighbour near;

        visible[k] = ground_around(&exposed, &ground, center);
        // A window without matches is harmless only if no area needs it.
        if (visible[k] && nearest(ground.index, center, 1, &near) &&
            *jobs[ground.window[near.i]].failure)
            miss(&misses, "%s", jobs[ground.window[near.i]].failure);

        // Soft film shows too little fine detail and can be matched all the
        // same. Matches may only add an area, and their absence excuses none.
        bool matched = true;

        for (int j = 0; j < 3 && matched && !visible[k]; j++)
            matched = sides_agree(evidence + j, blocks[j], center);

        visible[k] |= matched;
        // Coarse detail alone may be haze. It adds the area if the image can
        // measure it, and otherwise the area stays out as before.
        if (!visible[k] && ground_around(&exposed, &coarse, center)) {
            visible[k] = measurable(evidence, blocks, found, center);
            unmatched += !visible[k];
        }

        skipped += !visible[k];
    }

    if (skipped == areas.n)
        reject("no visible ground");

    log_line("%s skipped %d of %d areas without visible ground, %d of them with coarse detail but too "
             "few matches",
             f->film->id, skipped, areas.n, unmatched);

    // Without measured roads the image checks still cover every area.
    Tree *nowhere = tree_build(NULL, 0);
    RoadTest none = {.image_index = nowhere, .world_index = nowhere};
    Survey roads_here = {.f = f, .lines = lines, .ground = tree_build(ground.map, ground.n)};

    if (!survive(read_profiles, &roads_here))
        miss(&misses, "%s", failure_reason());

    for (int pass = 0; pass < 2; pass++) {
        void *phase = checkpoint();
        Scores *scores = result->checks + pass * 3;

        roads_here.context = &context[pass];
        if (!survive(measure_roads, &roads_here)) {
            miss(&misses, "%s", failure_reason());
            roads_here.test = &none;
        }

        RoadTest *test = roads_here.test;

        for (int k = 0; k < areas.n; k++)
            checked[k].pictured = visible[k];

        for (int j = 0; j < 3; j++) {
            road_scores(test, scores + j);
            check_cells(f, areas, visible, evidence + j, pass, j, test, scores + j, &misses, checked);
            if (scores[j].cells != areas.n)
                reject("incomplete validation");

            log_line("%s pass %d check %d: %d areas, %d image checks, median %.3f m p80 %.3f m",
                     f->film->id, pass + 1, j + 1, areas.n, scores[j].image_count, scores[j].image[0],
                     scores[j].image[1]);
        }

        Ground shown = {area_tree(areas, visible, checked), area_tree(areas, visible, NULL),
                        ground.index};

        check_places(f, result, test, &shown, scores, pass, &misses);

        for (int j = 1; j < 3; j++)
            scores[j].supported = scores->supported;

        rewind_work(phase);
    }

    int bad = 0, wider = 0;

    for (int k = 0; k < areas.n; k++)
        wider += checked[k].radius > AREA_RADIUS;

    log_line("%s measured %d areas over a wider circle", f->film->id, wider);

    for (int k = 0; k < areas.n; k++)
        if (checked[k].rule[0]) {
            log_area(f->film, areas.centers[k], checked + k);
            bad++;
        }

    log_line("%s bad areas %d/%d, bad settlements %d/%d", f->film->id, bad, areas.n, misses.bad_places,
             misses.places);
    if (*misses.reason)
        reject("%s, bad areas %d/%d, bad settlements %d/%d", misses.reason, bad, areas.n,
               misses.bad_places, misses.places);

    rewind_work(start);
}
