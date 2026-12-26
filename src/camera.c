#include "maps.h"
#include <float.h>

Matrix compose(Matrix a, Matrix b) {
    Matrix c = {{0}};

    for (int y = 0; y < 3; y++)
        for (int x = 0; x < 3; x++)
            for (int k = 0; k < 3; k++)
                c.v[y * 3 + x] += a.v[y * 3 + k] * b.v[k * 3 + x];

    return c;
}

Matrix inverse(Matrix a) {
    const double *m = a.v;
    Matrix q = {{m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
                 m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
                 m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3]}};
    double det = m[0] * q.v[0] + m[1] * q.v[3] + m[2] * q.v[6];

    for (int k = 0; k < 9; k++)
        q.v[k] /= det;

    return q;
}

Point mercator(Point p) {
    return pt(WORLD * p.x / 180., EARTH * asinh(tan(p.y * (M_PI / 180.))));
}

Point lonlat(Point p) {
    return pt(p.x * 180. / WORLD, atan(sinh(p.y / EARTH)) * (180. / M_PI));
}

Point camera_point(const Camera *c, Point p) {
    p = add(p, sample_grid(&c->grid, p));

    return add(p, sample_grid(&c->base, p));
}

double view_angle(const Camera *c, Point view) {
    return atan((view.x / c->span.x * 2. - 1.) * tan(c->theta));
}

// The plane of the view stands upright on the middle of the sweep. Rows
// above and below the straight one bend in it. Their distance is given in
// heights of the exposure from its middle.
Point film_view(const Camera *c, Point film) {
    const double *b = c->bounds;
    double sign = c->flip ? -1. : 1.;
    double a = sign * (film.x - (b[0] + b[2]) * .5) / (b[2] - b[0]) * 2 * c->theta;
    double y = sign * (film.y - (b[1] + b[3]) * .5) / (b[3] - b[1]) - c->row;

    return pt(c->span.x * .5 * (1 + tan(a) / tan(c->theta)),
              c->span.y * (.5 + y * cos(.7 * c->theta) / cos(a)));
}

// A long sweep looks at a round earth. Project a point of the map from the
// camera onto the level plane that touches the ground at the nadir.
Point level_ground(const Camera *c, Point p) {
    Point d = sub(p, c->nadir);

    return add(c->nadir, mul(d, 1 / (1 + c->curve * len2(d))));
}

// The camera flies on while it sweeps. Where it was depends on the angle
// at which it saw the point, and that hardly changes with the correction.
Point into_view(const Camera *c, Point p) {
    if (!(c->curve > 0))
        return project(c->camera, p);

    Point view = project(c->camera, level_ground(c, p));

    for (int i = 0; i < 3; i++)
        view = project(c->camera, level_ground(c, sub(p, mul(c->drift, view_angle(c, view)))));

    return view;
}

Point out_of_view(const Camera *c, Point view) {
    Point p = project(inverse(c->camera), view);

    if (!(c->curve > 0))
        return p;

    Point d = sub(p, c->nadir);
    double far = 2 / (1 + sqrt(fmax(0, 1 - 4 * c->curve * len2(d))));

    return add(add(c->nadir, mul(d, far)), mul(c->drift, view_angle(c, view)));
}

void camera_row(const Camera *c, Point start, double step, int n, Point *out) {
    const double *box = c->bounds;
    double tangent = tan(c->theta), ratio = cos(c->theta * .7), sign = c->flip ? -1 : 1;
    double cx = .5 * (box[0] + box[2]), cy = .5 * (box[1] + box[3]);

    for (int i = 0; i < n; i++) {
        Point p = camera_point(c, pt(start.x + i * step, start.y));
        Point t = into_view(c, mul(add(p, pt(.5, .5)), .25));
        double a = atan((t.x / c->span.x * 2. - 1.) * tangent);

        out[i] = pt(cx + sign * a / (2 * c->theta) * (box[2] - box[0]),
                    cy + sign * ((t.y / c->span.y - .5) * (box[3] - box[1]) * cos(a) / ratio +
                                 c->row * (box[3] - box[1])));
    }
}

Point scan_point(const Camera *c, Point xy) {
    Point result;

    camera_row(c, xy, 1, 1, &result);

    return result;
}

Point negative(const Camera *c, Point world) {
    return scan_point(c, sub(mul(project(c->axis, world), 4), pt(.5, .5)));
}

static double median(double *data, int n) {
    int k = n / 2;
    int lo = 0, hi = n - 1;

    while (lo < hi) {
        double pivot = data[(lo + hi) / 2];
        int left = lo, right = hi;

        while (left <= right) {
            while (left <= hi && data[left] < pivot)
                left++;

            while (right >= lo && data[right] > pivot)
                right--;

            if (left <= right) {
                double t = data[left];

                data[left++] = data[right];
                data[right--] = t;
            }
        }

        if (k <= right)
            hi = right;
        else if (k >= left)
            lo = left;
        else
            break;
    }

    if (n % 2)
        return data[k];

    double prev = data[0];

    for (int i = 1; i < k; i++)
        prev = fmax(prev, data[i]);

    return (prev + data[k]) * 0.5;
}

void smooth_points(Point *out, const double *samples, const intptr_t *ids, const double *d, size_t n,
                   int k, double radius) {
    if (k < 1 || k > NEAREST_CONTROLS)
        return;

    const double widths[] = {3, 1, 0.45};
    double x[NEAREST_CONTROLS], y[NEAREST_CONTROLS], wx[NEAREST_CONTROLS] = {0},
                                                     wy[NEAREST_CONTROLS] = {0}, space[NEAREST_CONTROLS];

    for (size_t node = 0; node < n; node++, ids += k, d += k) {
        for (int i = 0; i < k; i++) {
            x[i] = wx[i] = samples[4 * ids[i] + 2];
            y[i] = wy[i] = samples[4 * ids[i] + 3];
            double r = d[i] / radius;

            space[i] = exp(-0.5 * (r * r));
        }

        double u = median(wx, k), v = median(wy, k);

        for (int pass = 0; pass < 3; pass++) {
            double a = 0, b = 0, sum = 0;

            for (int j = 0; j < k; j++) {
                double dx = (x[j] - u) / widths[pass], dy = (y[j] - v) / widths[pass];
                double w = space[j] / (1 + (dx * dx + dy * dy));

                sum += w;
                a += w * x[j];
                b += w * y[j];
            }

            u = a / fmax(.05, sum);
            v = b / fmax(.05, sum);
        }

        out[node] = pt(u, v);
    }
}
