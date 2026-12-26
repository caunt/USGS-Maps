#include "maps.h"
#include <curl/curl.h>
#include <errno.h>
#include <fcntl.h>
#include <gdal.h>
#include <locale.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t selection = PTHREAD_MUTEX_INITIALIZER;
static Film **stored, **missing;
static int nstored, nmissing, finished;
static pthread_cond_t available = PTHREAD_COND_INITIALIZER;

static void align_film(Film *film) {
    log_line("Align %s", film->id);

    atomic_fetch_add(&app.active, 1);
    struct timespec start, end;

    clock_gettime(CLOCK_MONOTONIC, &start);
    Map *m = realign(film);

    clock_gettime(CLOCK_MONOTONIC, &end);
    double elapsed = (double)(end.tv_sec - start.tv_sec) + 1e-9 * (double)(end.tv_nsec - start.tv_nsec);

    if (publish(film, m)) {
        const Scores *s = m->checks;

        log_line("%s passed %d areas, %d places, image %.3f/%.3f m, %d roads %.3f/%.3f m in %.1f s",
                 film->id, m->cells, m->nplaces, s->image[0], s->image[1], s->road_count, s->roads[0],
                 s->roads[1], elapsed);
    } else {
        release_map(m);
        if (!atomic_load(&app.stop)) {
            atomic_fetch_add(&app.failed, 1);
            log_line("Failed %s in %.1f s | %s", film->id, elapsed,
                     *failure_reason() ? failure_reason() : "incomplete publication checks");
        }
    }

    atomic_fetch_sub(&app.active, 1);
}

// Both lists point into the same catalog, ordered by source size.
static void *align_stored(void *unused) {
    int i = 0, j = 0;

    omp_set_dynamic(0);
    omp_set_num_threads(app.threads);
    omp_set_max_active_levels(2);

    while (!atomic_load(&app.stop)) {
        pthread_mutex_lock(&selection);

        while (i == nstored && j == finished && j < nmissing && !atomic_load(&app.stop))
            pthread_cond_wait(&available, &selection);

        Film *film = i < nstored ? stored[i] : NULL;

        if (j < finished && (!film || missing[j] < film))
            film = missing[j++];
        else if (film)
            i++;

        pthread_mutex_unlock(&selection);

        if (!film || atomic_load(&app.stop))
            break;

        if (atomic_load(&film->archived))
            align_film(film);
    }

    return NULL;
}

static void *download_missing(void *unused) {
    for (int i = 0; i < nmissing && !atomic_load(&app.stop); i++) {
        Film *film = missing[i];

        log_line("Download %s", film->id);
        atomic_fetch_add(&app.transfers, 1);
        bool ok = download(film);

        atomic_store(&film->rate, 0);
        atomic_fetch_sub(&app.transfers, 1);
        if (!ok)
            log_line("Download failed %s", film->id);

        pthread_mutex_lock(&selection);
        finished++;
        pthread_cond_signal(&available);
        pthread_mutex_unlock(&selection);
    }

    return NULL;
}

static bool options(int argc, char **argv) {
    app.port = 26603;

    for (int i = 1; i < argc; i++) {
        const char *name = argv[i];

        if (!strcmp(name, "--help")) {
            puts("usgs-maps [--username NAME --token TOKEN] [--port PORT]");
            exit(EXIT_SUCCESS);
        }

        if (++i >= argc)
            return false;

        if (!strcmp(name, "--port")) {
            char *end;
            long port = strtol(argv[i], &end, 10);

            if (*end || port < 1 || port > 65535)
                return false;

            app.port = (int)port;
        } else {
            char **credential = NULL;

            if (!strcmp(name, "--username"))
                credential = &app.username;

            if (!strcmp(name, "--token"))
                credential = &app.token;

            if (!credential || *credential || !argv[i][0])
                return false;

            *credential = strdup(argv[i]);
            explicit_bzero(argv[i], strlen(argv[i]));
            if (!*credential)
                return false;
        }
    }

    return (app.username != NULL) == (app.token != NULL);
}

int main(int argc, char **argv) {
    umask(0077);
    if (!options(argc, argv)) {
        fputs("Invalid arguments. Run usgs-maps --help.\n", stderr);

        return EXIT_FAILURE;
    }

    if (!setlocale(LC_CTYPE, "C.UTF-8"))
        return EXIT_FAILURE;

    const char *dir[] = {"scratch", "store", "scans", "run", NULL};

    for (int i = 0; dir[i]; i++)
        if (mkdir(dir[i], 0700) && errno != EEXIST) {
            perror(dir[i]);

            return EXIT_FAILURE;
        }

    int lock = open("run/scan.lock", O_RDWR | O_CREAT | O_NOFOLLOW, 0600);

    if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB)) {
        perror("archive lock");

        return EXIT_FAILURE;
    }

    sigset_t signals;

    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    sigaddset(&signals, SIGINT);
    pthread_sigmask(SIG_BLOCK, &signals, NULL);
    signal(SIGPIPE, SIG_IGN);
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK)
        return EXIT_FAILURE;

    GDALAllRegister();
    if (!load_catalog()) {
        log_line("Cannot open the film and place catalogs in data/");

        return EXIT_FAILURE;
    }

    struct timespec now;

    clock_gettime(CLOCK_REALTIME, &now);
    app.started = (int64_t)now.tv_sec * 1000000000 + now.tv_nsec;
    cpu_set_t set;
    int cores = sched_getaffinity(0, sizeof set, &set) == 0 ? CPU_COUNT(&set) : 1;

    app.threads = imax(1, cores);
    stored = allocate((size_t)app.nfilms, sizeof *stored);
    missing = allocate((size_t)app.nfilms, sizeof *missing);

    for (int i = 0; i < app.nfilms; i++) {
        Film *f = app.film + i;

        if (atomic_load(&f->archived))
            stored[nstored++] = f;
        else {
            char partial[96];
            struct stat st;

            snprintf(partial, sizeof partial, "scratch/%s.part", f->id);
            if (!stat(partial, &st) && st.st_size <= f->bytes)
                atomic_store(&f->received, st.st_size);

            missing[nmissing++] = f;
        }
    }

    void *server = serve();

    if (!server) {
        log_line("Cannot bind port %d", app.port);

        return EXIT_FAILURE;
    }

    log_line("Listening on %d, %d stored scans, %d downloads, %d threads per scan", app.port, nstored,
             nmissing, app.threads);
    pthread_t aligner, downloader;

    if (nmissing && pthread_create(&downloader, NULL, download_missing, NULL))
        return EXIT_FAILURE;

    if (pthread_create(&aligner, NULL, align_stored, NULL))
        return EXIT_FAILURE;

    int signal_number;

    sigwait(&signals, &signal_number);
    pthread_mutex_lock(&selection);
    atomic_store(&app.stop, true);
    pthread_cond_signal(&available);
    pthread_mutex_unlock(&selection);
    stop_serving(server);
    pthread_join(aligner, NULL);
    if (nmissing)
        pthread_join(downloader, NULL);

    free(stored);
    free(missing);
    release_tile_caches();
    clear_catalog();
    if (app.token)
        explicit_bzero(app.token, strlen(app.token));

    free(app.username);
    free(app.token);
    GDALDestroyDriverManager();
    curl_global_cleanup();
    close(lock);

    return 0;
}
