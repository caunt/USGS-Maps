#include "road.h"
#include <stdlib.h>

static void classify(Reading *r) {
    const float(*v)[WIDE_LANE] = r->view->rows;
    float profile[WIDE_LANE], g[WIDE_LANE];

    for (int j = 0; j < WIDE_LANE; j++) {
        if (v[0][j] <= 1 || v[1][j] <= 1 || v[2][j] <= 1)
            return;

        profile[j] = (v[0][j] + v[1][j] + v[2][j]) / 3;
    }

    if (r->edge > 0 || r->strength <= CLEAR_ROAD)
        return;

    filter_rows(profile, g, 1, WIDE_LANE, 3);
    int start = 140 + (int)lrint(r->axis * 2);

    if (isfinite(r->relative)) {
        r->single = isfinite(r->optical) && r->strength > 25 && r->runner < .5 * r->strength;
        int end = start + (int)lrint(r->relative * 2);
        double trough = INFINITY;

        for (int i = 0; i <= 12; i++) {
            int idx = (int)lrint(start + (end - start) * (.2 + .05 * i));

            trough = fmin(trough, g[idx]);
        }

        r->paired = fmin(g[start], g[end]) - trough >= 25;
    } else {
        double depth = INFINITY;
        int a = 0, b = 0;

        for (int sign = -1; sign <= 1; sign += 2) {
            int low = 8;

            for (int i = 9; i <= 24; i++)
                if (g[start + i * sign] < g[start + low * sign])
                    low = i;

            double high = -INFINITY;

            for (int i = low + 6; i <= 40; i++)
                high = fmax(high, g[start + i * sign]);

            depth = fmin(depth, fmin(high, g[start]) - g[start + low * sign]);
            if (sign < 0)
                a = low;
            else
                b = low;
        }

        r->depth = depth;
        r->width = (a + b) * .5;
        r->median = abs(a - b) <= 6 && depth >= 10 && a >= 9 && b >= 9;
    }
}

static bool same_way(const Reading *a, const Reading *b) {
    return a->way->key == b->way->key && dot2(a->way->normal, b->way->normal) > .98;
}

static bool paired_peak(const Reading *samples, int index, const Tree *tree) {
    const Reading *r = samples + index;

    if (!(r->paired || r->median) || !isfinite(r->offset) || fabs(r->axis - r->offset) < 6)
        return false;

    void *point = checkpoint();
    Indices around_way = around(tree, r->way->center, 44.);
    double *other = temporary((size_t)around_way.n, sizeof(double)),
           *depth = temporary((size_t)around_way.n, sizeof(double));
    double *contrast = temporary((size_t)around_way.n, sizeof(double));
    int available = 0, same = 0, alternates = 0, others = 0;
    double low = INFINITY, high = -INFINITY, left = INFINITY, right = -INFINITY, merit = 0;
    bool good = true;

    for (int j = 0; j < around_way.n; j++) {
        int k = around_way.ids[j];
        const Reading *v = samples + k;

        if (!same_way(r, v))
            continue;

        available++;
        if (!(v->paired || v->median))
            continue;

        if (v->paired != r->paired) {
            good = false;
            break;
        }

        double width = r->paired ? v->relative : v->width;

        left = fmin(left, width);
        right = fmax(right, width);
        if (k != index)
            other[others++] = v->axis;

        low = fmin(low, v->axis);
        high = fmax(high, v->axis);
        contrast[same] = v->strength;
        depth[same++] = v->depth;
        merit += v->strength - fmax(0, v->runner);
        double d = v->axis - v->offset;

        if (isfinite(d) && fabs(d) >= 6 && fabs(d - (r->axis - r->offset)) < 5)
            alternates++;
    }

    good = good && same >= 3 && same >= .75 * available && high - low <= 5 &&
           (r->paired ? right - left <= 4 : (right - left <= 3 && percentile(depth, same, .5) >= 35)) &&
           fabs(r->axis - percentile(other, others, .5)) <= 3.5 &&
           percentile(contrast, same, .5) >= 25 && merit / same >= 8 && alternates >= 3 &&
           alternates >= .75 * same;
    rewind_work(point);

    return good;
}

void choose_lane(Reading *samples, int n, Tree *tree) {
    for (int i = 0; i < n; i++)
        classify(samples + i);

    for (int i = 0; i < n; i++)
        samples[i].selected = paired_peak(samples, i, tree);

    for (int i = 0; i < n; i++) {
        Reading *r = samples + i;

        if (!isfinite(r->offset) || (!r->single && !r->selected))
            continue;

        void *point = checkpoint();
        Indices neighbors = around(tree, r->way->center, 50);
        double *errors = temporary((size_t)neighbors.n, sizeof(double));
        int ways = 0, count = 0, positive = 0, negative = 0, links = 0;

        for (int j = 0; j < neighbors.n; j++) {
            Reading *v = samples + neighbors.ids[j];

            if (!same_way(r, v))
                continue;

            ways++;
            if (v->selected && length(sub(v->way->center, r->way->center)) <= 44.)
                links++;

            if (!r->single || !v->single || fabs(v->axis - r->axis) >= 3.5 ||
                fabs(v->relative - r->relative) >= 7)
                continue;

            double d = fabs(v->axis - v->optical) - fabs(v->axis - v->relative - v->optical);

            errors[count++] = d;
            positive += d > 0;
            negative += d < 0;
        }

        if (r->selected && links >= 3) {
            r->offset = r->axis;
            r->resolved = true;
        } else if (r->single && count >= 3 && count >= .5 * ways) {
            double change = percentile(errors, count, .5);

            if (change > 4 && positive >= .75 * count)
                r->offset = r->axis - r->relative;
            else if (change < -4 && negative >= .75 * count)
                r->offset = r->axis;
        }

        rewind_work(point);
    }
}
