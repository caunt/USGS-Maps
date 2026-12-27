#include "vision.h"

// A scanner may continue long past the end of the exposure. Require a
// straight transition over almost the full sheet height and a uniformly
// black margin. Retain two preview columns outside the first image pixels.
static int edge_width(Image im, bool right, int start, int gap, float black) {
    double *edges = temporary((size_t)im.h, sizeof(double));
    int found = 0;

    for (int y = 0; y < im.h; y++) {
        int x = gap;

        while (x < im.w && *at(im, right ? im.w - 1 - x : x, y) < 10)
            x++;

        // The perpendicular scanner border has no edge on this axis.
        // It still counts against the required full-height support below.
        if (x < im.w)
            edges[found++] = x;
    }

    if (found * 5 < im.h * 4) {
        discard(edges);

        return 0;
    }

    int lo = (int)floor(percentile(edges, found, .05)), hi = (int)ceil(percentile(edges, found, .95));

    discard(edges);
    if (lo - start < imax(5, im.w / 100) || lo <= gap + 2 || hi >= im.w - 1 ||
        hi - lo > imax(3, im.w / 100))
        return 0;

    int width = lo - 2;
    size_t light = 0;

    for (int y = 0; y < im.h; y++)
        for (int i = gap; i < width; i++)
            light += *at(im, right ? im.w - 1 - i : i, y) > black;

    int into = imin(im.w - 1, hi + 2), lit = 0;

    for (int y = 0; y < im.h; y++)
        lit += *at(im, right ? im.w - 1 - into : into, y) > 10;

    return light * 200 <= area(width - gap, im.h) && lit * 5 >= im.h * 4 ? width : 0;
}

// A printed label is black and white, with intermediate greys confined
// to the boundaries of the glyphs. Reject continuous tones, even faint
// ones, and require black background in the majority of every column.
static bool printer_ink(Image im, bool right, int end) {
    size_t white = 0, grey = 0;

    for (int x = 0; x < end; x++) {
        int i = right ? im.w - 1 - x : x, dark = 0;

        for (int y = 0; y < im.h; y++) {
            float v = *at(im, i, y);

            if (v <= 5) {
                dark++;
            } else if (v >= 250)
                white++;
            else {
                float low = v, high = v;

                for (int j = imax(0, y - 1); j <= imin(im.h - 1, y + 1); j++)
                    for (int u = imax(0, i - 1); u <= imin(im.w - 1, i + 1); u++) {
                        low = fminf(low, *at(im, u, j));
                        high = fmaxf(high, *at(im, u, j));
                    }

                grey += low > 5 || high < 250;
            }
        }

        if (dark * 2 <= im.h)
            return false;
    }

    return white >= (size_t)im.h && grey * 200 <= area(end, im.h);
}

int blank_margin(Image im, bool right) {
    int width = edge_width(im, right, 0, 0, 5);

    // A calibration wedge may have a straight edge of its own. Follow
    // the photograph out from the center to the nearest verified gutter.
    int first = 0;

    for (int i = 0; i < im.w / 2; i++) {
        int bright = 0;

        for (int y = 0; y < im.h; y++)
            bright += *at(im, right ? im.w - 1 - i : i, y) > 5;

        if (bright * 200 <= im.h)
            continue;

        if (first && i - first >= imax(5, im.w / 100))
            width = imax(width, edge_width(im, right, first, first, 5));
        else if (first && i - first > 2 && i >= imax(5, im.w / 100) && printer_ink(im, right, first))
            width = imax(width, edge_width(im, right, 0, first, 5));

        first = i + 1;
    }

    return width;
}

// Film between two exposures can be scanned well above black, and the next
// exposure may already follow. Walk outwards from the middle of the strip
// to the first straight edge from picture to an even band of dark film.
int gutter_margin(Image im, bool right) {
    int top = im.h / 8, rows = im.h - 2 * top, run = 0, least = imax(5, im.w / 100);
    double *level = temporary((size_t)im.w, sizeof(double)),
           *copy = temporary((size_t)im.w, sizeof(double));
    double *spread = temporary((size_t)im.w, sizeof(double)),
           *line = temporary((size_t)rows, sizeof(double));

    for (int x = 0; x < im.w; x++) {
        for (int y = 0; y < rows; y++)
            line[y] = *at(im, right ? x : im.w - 1 - x, top + y);

        copy[x] = level[x] = percentile(line, rows, .5);
        spread[x] = percentile(line, rows, .9) - percentile(line, rows, .1);
    }

    double picture = percentile(copy, im.w, .8);
    int margin = 0;

    for (int x = 0; x < im.w && !margin; x++) {
        run = level[x] < .4 * picture && spread[x] < .15 * picture ? run + 1 : 0;
        if (run < least)
            continue;

        int edge = x + 1 - run, inside = edge - 4, lit = 0;

        if (inside < 0)
            break;

        for (int y = 0; y < rows; y++)
            lit += *at(im, right ? inside : im.w - 1 - inside, top + y) > level[x] + .15 * picture;

        if (lit * 5 >= rows * 4)
            margin = im.w - edge;
    }

    discard(level);
    discard(copy);
    discard(spread);
    discard(line);

    return margin;
}

// A badly placed scanner rectangle may include part of the black leader
// above or below the exposure. Measure only from the outside, never from
// a dark band inside the photograph. Keep the original edges if uncertain.
Rect exposure_rows(Image preview, Rect box) {
    Image vertical = image(preview.h, preview.w);

    for (int y = 0; y < preview.h; y++)
        for (int x = 0; x < preview.w; x++)
            *at(vertical, y, x) = *at(preview, x, y);

    int top = edge_width(vertical, false, 0, 0, 1), bottom = edge_width(vertical, true, 0, 0, 1);

    discard(vertical.p);
    int height = box.bottom - box.top;

    if (top <= preview.h / 4 && bottom <= preview.h / 4) {
        box.top += (int)((int64_t)top * height / preview.h);
        box.bottom -= (int)((int64_t)bottom * height / preview.h);
    }

    return box;
}

// A scanner border can contain white text, black emulsion or interference
// rings. Use line medians to find a persistent step into the exposure.
static double line_level(const int *hist, int pixels) {
    int count = 0;

    for (int value = 0; value < 256; value++) {
        count += hist[value];
        if (count * 2 >= pixels)
            return value;
    }

    return 0;
}

static int boundary(const int *hist, int n, int pixels, bool reverse) {
    const int r = imax(3, n / 200);
    double *line = temporary((size_t)n, sizeof(double));

    for (int i = 0; i < n; i++)
        line[i] = line_level(hist + (reverse ? n - i - 1 : i) * 256, pixels);

    int edge = -1;
    double largest = 12, background = 0;

    for (int j = r; j < n / 4; j++) {
        double before = 0, after = 0;

        for (int t = 0; t < r; t++) {
            before += line[j - 1 - t];
            after += line[j + t];
        }

        before /= r;
        after /= r;
        if (after - before <= largest || after < 2 * before)
            continue;

        double next = 0;

        for (int t = r; t < 5 * r; t++)
            next += line[j + t];

        if (next / (4 * r) < before + .5 * (after - before))
            continue;

        edge = j;
        largest = after - before;
        background = before;
    }

    if (edge >= 0) {
        int start = edge;

        while (start > 0 && start > edge - 2 * r && line[start - 1] > background + .05 * largest)
            start--;

        // Keep a margin for the skew of the frame relative to the scanner.
        edge = imax(0, start - r);
    }

    discard(line);

    return edge;
}

// Film without a picture is even along the edge of the frame. A step inside
// the photograph has fields, forest and roads on its dark side as well.
static bool even_margin(const int *hist, int n, int pixels, bool reverse, int edge) {
    double *level = temporary((size_t)n, sizeof(double));
    int even = 0;

    for (int i = 0; i < n; i++)
        level[i] = line_level(hist + i * 256, pixels);

    double picture = percentile(level, n, .8);

    for (int i = 0; i < edge; i++) {
        const int *line = hist + (reverse ? n - i - 1 : i) * 256;
        int count = 0, low = -1, high = -1;

        for (int value = 0; value < 256 && high < 0; value++) {
            count += line[value];
            if (low < 0 && count * 5 >= pixels)
                low = value;

            if (count * 5 >= pixels * 4)
                high = value;
        }

        even += high - low < .15 * picture;
    }

    discard(level);

    return edge > 0 && even * 2 >= edge;
}

Rect gate_bounds(Image im, int width, int height, Rect prior) {
    int *cols = temporary(area(im.w, 256), sizeof(int)), *rows = temporary(area(im.h, 256), sizeof(int));

    for (int j = 0; j < im.h; j++)
        for (int i = 0; i < im.w; i++) {
            int lum = (int)clamp(*at(im, i, j) + .5, 0, 255);
            cols[i * 256 + lum]++;
            rows[j * 256 + lum]++;
        }

    int left = boundary(cols, im.w, im.h, false), right = boundary(cols, im.w, im.h, true);
    int top = boundary(rows, im.h, im.w, false), bottom = boundary(rows, im.h, im.w, true);
    bool lone_left = right < 0 && even_margin(cols, im.w, im.h, false, left),
         lone_right = left < 0 && even_margin(cols, im.w, im.h, true, right),
         lone_top = bottom < 0 && even_margin(rows, im.h, im.w, false, top),
         lone_bottom = top < 0 && even_margin(rows, im.h, im.w, true, bottom);

    discard(cols);
    discard(rows);

    // The frame continues on the next sheet where one side has no border.
    // The other may then only cut the supplied extent further.
    if (lone_left)
        prior.left = imax(prior.left, (int)floor((double)left * width / im.w));

    if (lone_right)
        prior.right = imin(prior.right, width - (int)floor((double)right * width / im.w));

    if (lone_top)
        prior.top = imax(prior.top, (int)floor((double)top * height / im.h));

    if (lone_bottom)
        prior.bottom = imin(prior.bottom, height - (int)floor((double)bottom * height / im.h));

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
