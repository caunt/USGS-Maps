#include "vision.h"
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <vl/kdtree.h>
#include <vl/sift.h>

// Fit the least-squares model on normalized image coordinates.
static bool model_fit(Matches m, enum Model model, const bool *mask, Matrix *out) {
    int n = 2 * (int)model;
    double a[8][9] = {{0}};

    for (int i = 0; i < m.n; i++) {
        if (mask && !mask[i])
            continue;

        double x = m.a[i].p.x, y = m.a[i].p.y, u = m.a[i].d.x, v = m.a[i].d.y;
        double row[2][8] = {{x, y, 1, 0, 0, 0, -u * x, -u * y}, {0, 0, 0, x, y, 1, -v * x, -v * y}};

        if (model == SIMILARITY) {
            row[1][0] = y;
            row[1][1] = -x;
            row[1][3] = 1;
        }

        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++)
                a[j][k] += row[0][j] * row[0][k] + row[1][j] * row[1][k];

            a[j][n] += row[0][j] * u + row[1][j] * v;
        }
    }

    for (int k = 0; k < n; k++) {
        int best = k;

        for (int j = k + 1; j < n; j++)
            if (fabs(a[j][k]) > fabs(a[best][k]))
                best = j;

        if (!(fabs(a[best][k]) > 1e-11))
            return false;

        for (int j = k; j <= n; j++) {
            double t = a[k][j];

            a[k][j] = a[best][j];
            a[best][j] = t;
        }

        double diag = a[k][k];

        for (int j = k; j <= n; j++)
            a[k][j] /= diag;

        for (int i = 0; i < n; i++)
            if (i != k) {
                double f = a[i][k];

                for (int j = k; j <= n; j++)
                    a[i][j] -= f * a[k][j];
            }
    }

    *out = identity();

    for (int k = 0; k < n; k++)
        out->v[k] = a[k][n];

    if (model == SIMILARITY) {
        out->v[5] = out->v[3];
        out->v[3] = -out->v[1];
        out->v[4] = out->v[0];
    }

    return true;
}

static unsigned next_index(unsigned *state) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;

    return *state;
}

int robust_fit(Matches m, enum Model kind, double tolerance, int iterations, Matrix *result,
               bool *mask) {
    int sample = (int)kind;

    if (m.n < sample)
        return 0;

    int best = 0;
    double distance = tolerance * tolerance, best_cost = INFINITY;
    unsigned state = 1;

    for (int step = 0; step < iterations; step++) {
        Match control[4];
        int selected[4];

        for (int k = 0; k < sample; k++) {
            bool used;

            do {
                selected[k] = (int)(next_index(&state) % (unsigned)m.n);
                used = false;

                for (int j = 0; j < k; j++)
                    if (selected[j] == selected[k])
                        used = true;
            } while (used);
            control[k] = m.a[selected[k]];
        }

        Matrix candidate;

        if (!model_fit((Matches){.a = control, .n = sample}, kind, NULL, &candidate))
            continue;

        int count = 0;
        double cost = 0;

        for (int k = 0; k < m.n; k++) {
            double d = len2(sub(project(candidate, m.a[k].p), m.a[k].d));

            if (d <= distance) {
                count++;
                cost += d;
            }
        }

        if (count > best || (best == count && cost < best_cost)) {
            best = count;
            best_cost = cost;
            *result = candidate;
            double fraction = (double)best / m.n;

            if (best == m.n)
                break;

            if (fraction > .01) {
                double target = log(.001) / log1p(-pow(fraction, sample));

                if (target < iterations)
                    iterations = (int)ceil(target);
            }
        }
    }

    if (best < sample)
        return 0;

    for (int pass = 0; pass < 2; pass++) {
        best = 0;

        for (int k = 0; k < m.n; k++) {
            mask[k] = len2(sub(project(*result, m.a[k].p), m.a[k].d)) <= distance;
            best += mask[k];
        }

        if (best < sample || !model_fit(m, kind, mask, result))
            return 0;
    }

    return best;
}

typedef struct {
    int n;
    float *descriptor;
    Point *position;
} Keypoints;

static Keypoints features(Image im, enum Subject subject) {
    int limit = subject == GROUND ? 18000 : subject == FAINT_FILM ? 9000 : 3600;
    double noise = subject == FAINT_FILM ? .1 : 100;
    Keypoints keys = {.descriptor = temporary(area(limit, 128), sizeof(float)),
                      .position = temporary((size_t)limit, sizeof(Point))};
    Image avg = image(im.w, im.h), squared = image(im.w, im.h);

    for (size_t i = 0; i < count_pixels(im); i++)
        squared.p[i] = im.p[i] * im.p[i];

    box_filter(im, avg, 31);
    box_filter(squared, squared, 31);

    for (size_t i = 0; i < count_pixels(im); i++) {
        double m = avg.p[i], sd = sqrt(fmax(0, squared.p[i] - m * m) + noise);

        avg.p[i] = (float)clamp(128 + 45 * (im.p[i] - m) / sd, 0, 255);
    }

    discard(squared.p);
    VlSiftFilt *s = vl_sift_new(im.w, im.h, -1, 3, 0);

    if (!s)
        reject("feature allocation failed");

    vl_sift_set_peak_thresh(s, 1.5);
    int status = vl_sift_process_first_octave(s, avg.p);

    while (status == 0 && keys.n < limit) {
        vl_sift_detect(s);
        const VlSiftKeypoint *k = vl_sift_get_keypoints(s);

        for (int i = 0; i < vl_sift_get_nkeypoints(s) && keys.n < limit; i++) {
            if (subject == GROUND && reserved((int)k[i].x / 24, (int)k[i].y / 24))
                continue;

            double angles[4];
            int count = vl_sift_calc_keypoint_orientations(s, angles, k + i);

            for (int j = 0; j < count && keys.n < limit; j++) {
                vl_sift_calc_keypoint_descriptor(s, keys.descriptor + 128 * keys.n, k + i, angles[j]);
                keys.position[keys.n++] = pt(k[i].x, k[i].y);
            }
        }

        status = vl_sift_process_next_octave(s);
    }

    vl_sift_delete(s);
    discard(avg.p);

    return keys;
}

Matches landmarks(Image a, Image b, enum Subject subject) {
    Matches m = {0};
    Keypoints x = features(a, subject), y = features(b, subject);

    if (x.n >= 20 && y.n >= 20) {
        VlKDForest *tree = vl_kdforest_new(VL_TYPE_FLOAT, 128, 2, VlDistanceL2);

        vl_kdforest_build(tree, (vl_size)y.n, y.descriptor);
        vl_kdforest_set_max_num_comparisons(tree, 256);

        for (int i = 0; i < x.n; i++) {
            VlKDForestNeighbor match[2] = {{0}};

            vl_kdforest_query(tree, match, 2, x.descriptor + 128 * i);
            if (match[0].index < (vl_uindex)y.n && match[0].distance < .79 * .79 * match[1].distance)
                add_match(&m, x.position[i], y.position[match[0].index]);
        }

        vl_kdforest_delete(tree);
    }

    discard(x.descriptor);
    discard(x.position);
    discard(y.position);
    discard(y.descriptor);

    return m;
}

static Image crop_end(const Sheet *s, bool right, int scale) {
    int n = imin(11000, s->w / 2), x = right ? s->w - n : 0;

    return read_sheet(s, (Rect){x, 0, x + n, s->h}, n / scale, s->h / scale);
}

// A photometric patch follows a physical feature across adjacent scans.
// Search in both directions so repeated marks cannot prove a seam alone.
static Point follow(Image a, Image b, Point p, Point expected) {
    int x = (int)lrint(p.x), y = (int)lrint(p.y), u = (int)lrint(expected.x), v = (int)lrint(expected.y);

    if (x < 10 || y < 10 || x + 10 >= a.w || y + 10 >= a.h || u < 14 || v < 14 || u + 14 >= b.w ||
        v + 14 >= b.h)
        return pt(NAN, NAN);

    double scores[9][9];
    double best = -1;
    int bx = 0, by = 0;

    for (int j = -4; j <= 4; j++)
        for (int i = -4; i <= 4; i++) {
            double ab = 0, aa = 0, bb = 0, sa = 0, sb = 0;

            for (int r = -10; r <= 10; r++)
                for (int t = -10; t <= 10; t++) {
                    double h = *at(a, x + t, y + r), k = *at(b, u + i + t, v + j + r);
                    aa += h * h;
                    bb += k * k;
                    ab += h * k;
                    sa += h;
                    sb += k;
                }

            double score =
                (ab - sa * sb / 441.) / sqrt(fmax(1, (aa - sa * sa / 441.) * (bb - sb * sb / 441.)));
            scores[j + 4][i + 4] = score;
            if (score > best) {
                best = score;
                bx = i + 4;
                by = j + 4;
            }
        }

    if (best < .6 || !bx || !by || bx == 8 || by == 8)
        return pt(NAN, NAN);

    double dx = (scores[by][bx + 1] - scores[by][bx - 1]) /
                (2 * fmax(1e-9, 2 * best - scores[by][bx + 1] - scores[by][bx - 1]));
    double dy = (scores[by + 1][bx] - scores[by - 1][bx]) /
                (2 * fmax(1e-9, 2 * best - scores[by + 1][bx] - scores[by - 1][bx]));

    return pt(u + bx - 4 + dx + p.x - x, v + by - 4 + dy + p.y - y);
}

static void track(Matches *full, Image source, Image dest, Point p, Point expected, Matrix a, Matrix b) {
    Point q = follow(source, dest, p, expected);

    if (isfinite(q.x) && length(sub(p, follow(dest, source, q, p))) < .8)
        add_match(full, project(a, p), project(b, q));
}

typedef struct {
    Matrix matrix;
    int start, end, difference;
} Join;

// A scan can be level-adjusted after clipping. The resulting plateau
// still has no local detail even if it ends below white or above black.
static bool flat_sample(Image im, int x, int y) {
    float value = *at(im, x, y);

    if (value <= 1 || value >= 254)
        return true;

    for (int v = y - 3; v <= y + 3; v++)
        for (int u = x - 3; u <= x + 3; u++)
            if (*at(im, u, v) != value)
                return false;

    return true;
}

// Compare the same part of the negative in the two original scans.
// Count a loss only where the other copy has detail.
static int exposure_difference(Image a, Image b, Matrix left, Matrix right, Matrix fit, Rect first,
                               Rect next) {
    Matrix to_other = compose(inverse(right), compose(fit, left));
    int lost = 0, count = 0;

    for (int y = 4; y < a.h - 3; y += 8)
        for (int x = 4; x < a.w - 3; x += 8) {
            Point p = project(left, pt(x, y)), q = project(fit, p);
            if (p.x < first.left || p.x >= first.right || p.y < first.top || p.y >= first.bottom ||
                q.x < next.left || q.x >= next.right || q.y < next.top || q.y >= next.bottom)
                continue;

            Point r = project(to_other, pt(x, y));
            int u = (int)lrint(r.x), v = (int)lrint(r.y);
            if (u < 3 || u >= b.w - 3 || v < 3 || v >= b.h - 3)
                continue;

            lost += flat_sample(a, x, y) - flat_sample(b, u, v);
            count++;
        }

    // A difference smaller than the patch support tolerance is a tie.
    if (100 * abs(lost) <= count)
        return 0;

    return lost > 0 ? 1 : -1;
}

// Filling a blank canvas reads the clearer sheet first. Compositing by
// replacement reads it last. Preserve the input order for equal exposures.
void sheet_order(const Camera *c, int *order, bool fill) {
    for (int i = 0; i < c->n; i++) {
        int j = i;

        while (j > 0) {
            int diff = c->sheet[i].clarity - c->sheet[order[j - 1]].clarity;

            if (fill ? diff <= 0 : diff >= 0)
                break;

            order[j] = order[j - 1];
            j--;
        }

        order[j] = i;
    }
}

static int seam(const Sheet *a, const Sheet *b, bool right, enum Subject subject, Join *join) {
    Image source = crop_end(a, right, 3), dest = crop_end(b, !right, 3);
    Image u = reduce_image(source, 3), v = reduce_image(dest, 3);
    Matches links = landmarks(u, v, subject);
    bool *mask = temporary((size_t)links.n, sizeof(bool));
    Matrix fit = identity();
    int n = robust_fit(links, SIMILARITY, 2., 5000, &fit, mask);

    if (n < 15)
        return 0;

    Matrix large = resize_map(source.w, source.h, u.w, u.h),
           other = resize_map(dest.w, dest.h, v.w, v.h);
    int wa = imin(11000, a->w / 2), wb = imin(11000, b->w / 2);
    Matrix a_scale = resize_map(wa, a->h, source.w, source.h),
           b_scale = resize_map(wb, b->h, dest.w, dest.h);

    if (right)
        a_scale.v[2] += a->w - wa;
    else
        b_scale.v[2] += b->w - wb;

    Matches full = {0};

    if (subject == FAINT_FILM) {
        // Low contrast can concentrate keypoints on one edge. Use their
        // transform only to locate independent patches across the overlap.
        Matrix prediction = compose(other, compose(fit, inverse(large)));

        box_filter(source, source, 3);
        box_filter(dest, dest, 3);

        for (int y = 15; y < source.h - 15; y += 60)
            for (int x = 15; x < source.w - 15; x += 60) {
                Point p = pt(x, y);
                track(&full, source, dest, p, project(prediction, p), a_scale, b_scale);
            }

        discard(mask);
        mask = temporary((size_t)full.n, sizeof(bool));
    } else {
        for (int i = 0; i < links.n; i++)
            if (mask[i])
                track(&full, source, dest, project(large, links.a[i].p), project(other, links.a[i].d),
                      a_scale, b_scale);
    }

    n = robust_fit(full, SIMILARITY, 6, 5000, &fit, mask);
    if (n < 30)
        return 0;

    double low = INFINITY, high = -INFINITY;
    int start = (right ? b : a)->w, end = 0;
    double *errors = temporary((size_t)n, sizeof(double));
    int j = 0;

    for (int i = 0; i < full.n; i++)
        if (mask[i]) {
            Match m = full.a[i];
            start = imin(start, (int)floor(right ? m.d.x : m.p.x));
            end = imax(end, (int)floor(right ? m.p.x : m.d.x) + 1);
            low = fmin(low, m.p.y);
            high = fmax(high, m.p.y);
            errors[j++] = length(sub(project(fit, m.p), m.d));
        }

    if (high - low < a->h * .24 || percentile(errors, n, .9) > 3.5 || percentile(errors, n, .5) > 3 ||
        fabs(hypot(fit.v[0], fit.v[3]) - 1) > .035 || fabs(fit.v[1]) > .04)
        return 0;

    *join = (Join){fit, start, end,
                   exposure_difference(source, dest, a_scale, b_scale, fit, a->clip, b->clip)};

    return n;
}

typedef struct {
    Camera *cam;
    int order[MAX_SHEETS], group[MAX_SHEETS], gap;
    bool used[2 * MAX_SHEETS];
    int votes[2 * MAX_SHEETS];
    Join links[2 * MAX_SHEETS];
} Seams;

static bool available(const Seams *s, int i) {
    int j = i / 2;

    return s->group[j] != s->group[j + s->gap] && !s->used[i] && !s->used[(i ^ 1) + 2 * s->gap];
}

static void compare_ends(int i, void *data) {
    Seams *s = data;
    int j = i / 2;

    s->votes[i] = 0;
    if (!available(s, i))
        return;

    vl_rand_init(vl_get_rand());
    void *mark = checkpoint();

    s->votes[i] = seam(s->cam->sheet + s->order[j], s->cam->sheet + s->order[j + s->gap], i % 2, FILM,
                       &s->links[i]);
    rewind_work(mark);
}

// Each component is expressed in its first sheet's coordinates. A new
// overlap transfers every sheet in the second component into that frame.
static bool connect_sheets(Seams *s, int j) {
    int k = j + s->gap, i = 2 * j;
    Sheet *a = s->cam->sheet + s->order[j], *b = s->cam->sheet + s->order[k];

    if (s->group[j] == s->group[k])
        return false;

    for (int side = i; side <= i + 1; side++)
        if (!available(s, side))
            s->votes[side] = 0;

    if (!s->votes[i] && !s->votes[i + 1]) {
        for (int side = i; side <= i + 1; side++) {
            if (!available(s, side))
                continue;

            void *mark = checkpoint();

            s->votes[side] = seam(a, b, side % 2, FAINT_FILM, &s->links[side]);
            rewind_work(mark);
        }
    }

    if (s->votes[i + 1] > s->votes[i])
        i++;

    if (!s->votes[i])
        return false;

    s->used[i] = true;
    s->used[(i ^ 1) + 2 * s->gap] = true;
    Join link = s->links[i];
    Matrix move = compose(inverse(b->transform), compose(link.matrix, a->transform));
    int gain = a->clarity + link.difference - b->clarity;
    int src = s->group[k], dst = s->group[j];

    if (src < dst) {
        move = inverse(move);
        gain = -gain;
        src = s->group[j];
        dst = s->group[k];
    }

    for (int p = 0; p < s->cam->n; p++)
        if (s->group[p] == src) {
            Sheet *part = s->cam->sheet + s->order[p];
            part->transform = compose(part->transform, move);
            part->clarity += gain;
            s->group[p] = dst;
        }

    // Keep the full verified overlap and both outer edges of the negative.
    Rect *left = i % 2 ? &a->clip : &b->clip;
    Rect *right = i % 2 ? &b->clip : &a->clip;

    left->right = imax(left->right, link.end);
    right->left = imin(right->left, link.start);

    return true;
}

void join_sheets(Camera *c) {
    if (c->n < 1 || c->n > MAX_SHEETS)
        reject("no film sheets");

    Seams s = {.cam = c};

    for (int i = 0; i < c->n; i++) {
        int j = i;

        while (j && strcasecmp(c->sheet[s.order[j - 1]].name, c->sheet[i].name) > 0) {
            s.order[j] = s.order[j - 1];
            j--;
        }

        s.order[j] = i;
        s.group[i] = i;
        c->sheet[i].transform = identity();
        c->sheet[i].clarity = 0;
    }

    // File names suggest neighbours but cannot establish physical order.
    // Search farther only across unconnected components and unused ends.
    int joins = 0;

    for (s.gap = 1; s.gap < c->n && joins < c->n - 1; s.gap++) {
        parallel_for(2 * (c->n - s.gap), compare_ends, &s);

        for (int j = 0; j < c->n - s.gap; j++)
            joins += connect_sheets(&s, j);
    }

    int minimum = 0;

    for (int j = 1; j < c->n; j++) {
        if (s.group[j - 1] != s.group[j])
            reject("no verified overlap between sheets %d and %d", s.order[j - 1], s.order[j]);

        minimum = imin(minimum, c->sheet[s.order[j]].clarity);
    }

    for (int j = 0; j < c->n; j++)
        c->sheet[j].clarity -= minimum;
}
