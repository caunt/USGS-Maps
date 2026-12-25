#include "vision.h"
#include <fftw3.h>
#include <pthread.h>
#include <string.h>

// A plan belongs to one worker. Only FFTW's planning step needs a lock.
static pthread_mutex_t plans = PTHREAD_MUTEX_INITIALIZER;

struct Matcher {
    int w, h, c, columns;
    size_t size, bins;
    double *sum;
    float *signal;
    fftwf_complex *search, *pattern, *product;
    fftwf_plan forward, backward;
};

// Avoid expensive prime-length Fourier transforms on odd-sized scans.
static int fft_size(int n) {
    for (;; n++) {
        int f = n;

        for (int k = 2; k <= 5; k++)
            while (f % k == 0)
                f /= k;

        if (f == 1)
            return n;
    }
}

Matcher *new_matcher(int w, int h, int channels) {
    if (w <= 0 || h <= 0 || channels < 1 || channels > 3 || area(w, h) > 50000000)
        reject("invalid template search");

    Matcher *m = temporary(1, sizeof *m);

    m->w = w;
    m->h = h;
    m->c = channels;
    m->columns = fft_size(w);
    int rows = fft_size(h);

    m->size = area(m->columns, rows);
    m->bins = area(1 + m->columns / 2, rows);
    m->sum = temporary(area(w + 1, h + 1) * (size_t)(channels + 1), sizeof(double));
    m->signal = temporary(m->size, sizeof(float));
    m->search = temporary(m->bins * channels, sizeof(fftwf_complex));
    m->pattern = temporary(m->bins, sizeof(fftwf_complex));
    m->product = temporary(m->bins, sizeof(fftwf_complex));
    pthread_mutex_lock(&plans);
    m->forward = fftwf_plan_dft_r2c_2d(rows, m->columns, m->signal, m->pattern, FFTW_ESTIMATE);
    m->backward = fftwf_plan_dft_c2r_2d(rows, m->columns, m->product, m->signal, FFTW_ESTIMATE);
    pthread_mutex_unlock(&plans);
    if (!m->forward || !m->backward) {
        close_matcher(m);
        reject("cannot plan correlation");
    }

    return m;
}

void close_matcher(Matcher *m) {
    pthread_mutex_lock(&plans);
    if (m->forward)
        fftwf_destroy_plan(m->forward);

    if (m->backward)
        fftwf_destroy_plan(m->backward);

    pthread_mutex_unlock(&plans);
    discard(m->sum);
    discard(m->signal);
    discard(m->search);
    discard(m->pattern);
    discard(m->product);
    discard(m);
}

void matcher_set(Matcher *m, const float *src, int pitch, size_t plane) {
    int w = m->w, h = m->h, stride = w + 1;
    size_t span = area(w + 1, h + 1);
    double *sq = m->sum + span * m->c;

    memset(sq, 0, span * sizeof(double));

    for (int c = 0; c < m->c; c++) {
        double *p = m->sum + span * c;

        if (m->size != area(w, h))
            memset(m->signal, 0, m->size * sizeof(float));

        for (int y = 0; y < h; y++) {
            const float *row = src + c * plane + y * pitch;

            memcpy(m->signal + y * m->columns, row, (size_t)w * sizeof(float));
            double sum = 0, square = 0;

            for (int x = 0; x < w; x++) {
                double a = row[x];

                sum += a;
                square += a * a;
                int i = y * stride + x + 1;

                p[i + stride] = p[i] + sum;
                sq[i + stride] += square;
            }
        }

        fftwf_execute(m->forward);
        memcpy(m->search + c * m->bins, m->pattern, m->bins * sizeof(fftwf_complex));
    }

    for (int y = 0; y < h; y++)
        for (int x = 1; x <= w; x++)
            sq[(y + 1) * stride + x] += sq[y * stride + x];
}

void matcher_scores(Matcher *m, const float *source, int w, int h, int pitch, size_t plane, float *out,
                    bool normalized) {
    if (w > m->w || h > m->h || w <= 0 || h <= 0)
        reject("template exceeds source image");

    double energy = 0, count = (double)w * h;

    for (int c = 0; c < m->c; c++) {
        memset(m->signal, 0, m->size * sizeof(float));
        if (normalized) {
            double sum = 0;

            for (int y = 0; y < h; y++) {
                const float *row = source + c * plane + y * pitch;

                for (int x = 0; x < w; x++) {
                    double v = row[x];

                    energy += v * v;
                    sum += v;
                }
            }

            double mean = sum / count;

            energy -= sum * mean;

            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    m->signal[y * m->columns + x] = (float)(source[c * plane + y * pitch + x] - mean);
        } else {
            for (int y = 0; y < h; y++)
                memcpy(m->signal + y * m->columns, source + c * plane + y * pitch, w * sizeof(float));
        }

        fftwf_execute(m->forward);

        for (size_t i = 0; i < m->bins; i++) {
            float *a = m->search[c * m->bins + i], *b = m->pattern[i];

            float real = a[0] * b[0] + a[1] * b[1], imag = a[1] * b[0] - a[0] * b[1];

            m->product[i][0] = (c ? m->product[i][0] : 0.f) + real;
            m->product[i][1] = (c ? m->product[i][1] : 0.f) + imag;
        }
    }

    fftwf_execute(m->backward);
    int stride = m->w + 1;
    size_t span = area(stride, m->h + 1);

    for (int y = 0; y <= m->h - h; y++)
        for (int x = 0; x <= m->w - w; x++) {
            double corr = m->signal[y * m->columns + x] / (double)m->size;
            if (normalized) {
                double norm = 0;

                for (int c = 0; c <= m->c; c++) {
                    double *p = m->sum + c * span + y * stride + x;
                    double v = (p[h * stride + w] - p[w]) - (p[h * stride] - p[0]);
                    norm += c == m->c ? v : -v * v / count;
                }

                corr = norm > 1e-12 && energy > 1e-12 ? clamp(corr / sqrt(norm * energy), -1, 1) : 0;
            }

            *out++ = (float)corr;
        }
}

void match_template(Image target, Image source, Image result, int channels) {
    if (source.w - target.w + 1 != result.w || source.h - target.h + 1 != result.h)
        reject("template dimensions");

    Matcher *m = new_matcher(source.w, source.h, channels);

    matcher_set(m, source.p, source.w, count_pixels(source));
    matcher_scores(m, target.p, target.w, target.h, target.w, count_pixels(target), result.p, true);
    close_matcher(m);
}

void correlation_fft(float *out, const float *film, const float *target, int w, int h, const int *p,
                     int n, int patch, int reach, int channels) {
    int size = patch + 2 * reach, side = 2 * reach + 1;
    Matcher *m = new_matcher(size, size, channels);

    for (int i = 0; i < n; i++) {
        int x = p[2 * i], y = p[2 * i + 1];

        if (x < reach || y < reach || x > w - patch - reach || y > h - patch - reach) {
            close_matcher(m);
            reject("search outside image");
        }

        matcher_set(m, film + (y - reach) * w + x - reach, w, area(w, h));
        matcher_scores(m, target + y * w + x, patch, patch, w, area(w, h), out + area(side, side) * i,
                       true);
    }

    close_matcher(m);
}

Matches patches(Image target, Image source, int stride, double support, int radius) {
    if (target.w != source.w || target.h != source.h)
        reject("unequal search grids");

    Matches matches = {0};
    int half = 20 + radius, side = 2 * radius + 1;
    Matcher *m = new_matcher(2 * half, 2 * half, 1);
    float *scores = scratch_array(area(side, side), sizeof(float));

    for (int y = half; y < target.h - half; y += stride)
        for (int x = half; x < target.w - half; x += stride) {
            int a = 0, b = 0;

            for (int j = y - 20; j < y + 20; j++)
                for (int i = x - 20; i < x + 20; i++)
                    a += *at(target, i, j) != 0;

            if (a < support * 40 * 40)
                continue;

            for (int j = y - half; j < y + half; j++)
                for (int i = x - half; i < x + half; i++)
                    b += *at(source, i, j) != 0;

            if (b < support * 4 * half * half)
                continue;

            matcher_set(m, at(source, x - half, y - half), source.w, count_pixels(source));
            matcher_scores(m, at(target, x - 20, y - 20), 40, 40, target.w, count_pixels(target), scores,
                           true);
            int k = 0;

            for (int i = 1; i < side * side; i++)
                if (scores[i] > scores[k])
                    k = i;

            int u = k % side, v = k / side;
            if (scores[k] < .18 || u == 0 || u == side - 1 || v == 0 || v == side - 1)
                continue;

            double xx = 2. * scores[k] - scores[k - 1] - scores[k + 1],
                   yy = 2. * scores[k] - scores[k - side] - scores[k + side];
            double xy = (scores[k - side + 1] + scores[k + side - 1] - scores[k - side - 1] -
                         scores[k + side + 1]) *
                        .25;
            double det = xx * yy - xy * xy;
            if (det <= 1e-7)
                continue;

            double dx = .5 * (scores[k + 1] - scores[k - 1]),
                   dy = .5 * (scores[k + side] - scores[k - side]);
            double subx = (yy * dx - xy * dy) / det, suby = (xx * dy - xy * dx) / det;
            if (fabs(subx) < 1 && fabs(suby) < 1)
                add_match(&matches, pt(x - .5, y - .5),
                          pt(x + u - radius - .5 + subx, y + v - radius - .5 + suby));
        }

    close_matcher(m);
    discard(scores);
    if (matches.n < 20)
        reject("too few independent image landmarks (%d, %dx%d, step %d)", matches.n, target.w, target.h,
               stride);

    return matches;
}
