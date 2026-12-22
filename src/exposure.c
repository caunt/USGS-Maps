#include "vision.h"

// A film gate produces an abrupt transition across most rows or columns.
// Printed titles and isolated frame marks do not continue into the exposure.
static int boundary(const double *line, int n, bool reversed) {
    int r = imax(3, n / 200);
    double *from_edge = temporary((size_t)n, sizeof(double));

    for (int i = 0; i < n; i++)
        from_edge[i] = line[reversed ? n - 1 - i : i];

    int at_edge = -1;
    double rise = .45;

    for (int j = r; j < n / 4; j++) {
        double outside = 0, inside = 0;

        for (int k = 0; k < r; k++) {
            outside += from_edge[j - r + k];
            inside += from_edge[j + k];
        }

        if (outside > .3 * r || inside < .55 * r || inside - outside <= rise * r)
            continue;

        double continuous = 0;

        for (int k = j + r; k < j + 5 * r; k++)
            continuous += from_edge[k];

        if (continuous < 4 * r * .55)
            continue;

        rise = (inside - outside) / r;
        at_edge = j;
    }

    if (at_edge >= 0) {
        // Include the first part of the transition, including any skew at the edge.
        int start = at_edge;

        while (start > 0 && start >= at_edge - 2 * r && from_edge[start - 1] > .05)
            start--;

        at_edge = imax(0, start - 1);
    }

    discard(from_edge);

    return at_edge;
}

Rect gate_bounds(Image im, int width, int height, Rect prior) {
    double *cols = temporary((size_t)im.w, sizeof(double)),
           *rows = temporary((size_t)im.h, sizeof(double));

    for (int j = 0; j < im.h; j++)
        for (int i = 0; i < im.w; i++)
            if (*at(im, i, j) > 16) {
                cols[i] += 1. / im.h;
                rows[j] += 1. / im.w;
            }

    int left = boundary(cols, im.w, false), right = boundary(cols, im.w, true);
    int top = boundary(rows, im.h, false), bottom = boundary(rows, im.h, true);

    discard(cols);
    discard(rows);
    // Opposite sides corroborate the gate; otherwise preserve the supplied extent.
    if (left >= 0 && right >= 0) {
        prior.left = (int)floor((double)left * width / im.w);
        prior.right = width - (int)floor((double)right * width / im.w);
    }

    if (top >= 0 && bottom >= 0) {
        prior.top = (int)floor((double)top * height / im.h);
        prior.bottom = height - (int)floor((double)bottom * height / im.h);
    }

    return prior;
}

// Rotate the metric coordinate system with the negative, keeping both the
// world-to-film transform and the physical spacing of the audit grid fixed.
void orient_axes(Frame *f, Matches *ties) {
    Camera *cam = &f->camera;
    Matrix back = inverse(cam->camera);
    Point corners[4];

    for (int i = 0; i < 4; i++)
        corners[i] = project(back, pt(i & 1 ? cam->span.x : 0, i & 2 ? cam->span.y : 0));

    Point axis = {0};

    for (int j = 0; j < 2; j++) {
        Point across = sub(corners[2 * j + 1], corners[2 * j]);
        Point down = sub(corners[j + 2], corners[j]);

        if (!(length(across) > 0 && length(down) > 0))
            reject("degenerate film axes");

        axis = add(axis, mul(across, 1 / length(across)));
        axis = add(axis, mul(pt(down.y, -down.x), 1 / length(down)));
    }

    if (!(length(axis) > 1.))
        reject("inconsistent film axes");

    axis = mul(axis, 1 / length(axis));
    Matrix rot = {{axis.x, axis.y, 0, -axis.y, axis.x, 0, 0, 0, 1}};
    Point center = mul(cam->span, .5);
    Point shift = sub(center, project(rot, project(back, center)));

    rot.v[2] = shift.x;
    rot.v[5] = shift.y;
    cam->camera = compose(cam->camera, inverse(rot));
    cam->axis = compose(rot, cam->axis);
    frame_axes(f);

    for (int i = 0; i < ties->n; i++) {
        Point p = mul(add(ties->a[i].p, pt(.5, .5)), .25);

        ties->a[i].p = sub(mul(project(rot, p), 4.), pt(.5, .5));
    }
}
