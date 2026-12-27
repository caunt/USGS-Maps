#include "vision.h"
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Every allocation for a running alignment is owned by its thread. A
// rejected scan releases the same scratch space as a successful scan.
typedef struct Block Block;

struct Block {
    Block *previous, *next;
};

static _Thread_local Block *head;
static _Thread_local jmp_buf *failure;
static _Thread_local char reason[256];
static _Thread_local const atomic_bool *group_failed;
static _Thread_local bool abandoned; // The failure concerns the whole scan.

// A failed window makes the remaining work on this scan unnecessary.
bool scan_stopped(void) {
    return atomic_load(&app.stop) || (group_failed && atomic_load(group_failed));
}

const char *failure_reason(void) {
    return reason;
}

static void push(Block *p) {
    p->next = NULL;
    p->previous = head;
    if (head)
        head->next = p;

    head = p;
}

static void *reserve(size_t count, size_t width, bool clear) {
    if (!width || count > (SIZE_MAX - sizeof(Block)) / width)
        reject("invalid array size");

    size_t bytes = sizeof(Block) + count * width;
    Block *p = clear ? calloc(1, bytes) : malloc(bytes);

    if (!p)
        reject("out of memory");

    push(p);

    return p + 1;
}

void *temporary(size_t count, size_t width) {
    return reserve(count, width, true);
}

// For arrays that are fully written before they are first read.
void *scratch_array(size_t count, size_t width) {
    return reserve(count, width, false);
}

void discard(void *ptr) {
    if (!ptr)
        return;

    Block *p = (Block *)ptr - 1;

    if (p->next)
        p->next->previous = p->previous;
    else
        head = p->previous;

    if (p->previous)
        p->previous->next = p->next;

    free(p);
}

void *checkpoint(void) {
    return head;
}

void rewind_keeping(void *point, void *data) {
    Block *saved = NULL;

    while (head && head != point) {
        Block *old = head;

        head = old->previous;
        if (old + 1 == data)
            saved = old;
        else
            free(old);
    }

    if (head)
        head->next = NULL;

    if (saved)
        push(saved);
}

void rewind_work(void *point) {
    rewind_keeping(point, NULL);
}

_Noreturn void reject(const char *format, ...) {
    va_list args;

    va_start(args, format);
    vsnprintf(reason, sizeof reason, format, args);
    va_end(args);
    if (!failure) {
        log_line("%s", reason);
        abort();
    }

    longjmp(*failure, 1);
}

// No part of the scan can go on after this, whatever its caller survives.
_Noreturn void abandon(const char *cause) {
    abandoned = true;
    reject("%s", cause);
}

static bool call(void (*fn)(void *), void *context) {
    jmp_buf env;
    jmp_buf *parent = failure;

    failure = &env;
    reason[0] = 0;
    abandoned = false;
    volatile bool ok = false;

    if (setjmp(env) == 0) {
        fn(context);
        ok = true;
    }

    failure = parent;

    return ok;
}

bool attempt(void (*fn)(void *), void *context) {
    if (failure)
        abort();

    bool ok = call(fn, context);

    rewind_work(NULL);

    return ok;
}

// Run part of a scan inside another attempt. A failure releases only the
// memory of this part, and the caller decides how to go on.
bool survive(void (*fn)(void *), void *context) {
    void *mark = checkpoint();

    if (call(fn, context))
        return true;

    rewind_work(mark);
    if (atomic_load(&app.stop))
        reject("stopped");

    if (abandoned)
        longjmp(*failure, 1);

    return false;
}

typedef struct {
    void (*fn)(int, void *);
    void *context;
    int index;
    Block *tail;
    char error[256];
    bool abandoned;
} Task;

static void start_task(void *arg) {
    Task *job = arg;

    job->fn(job->index, job->context);
}

// Each region owns a separate allocation chain until it rejoins its parent.
void parallel_for(int n, void (*fn)(int, void *), void *ctx) {
    int workers = imin(n, parallelism());

    if (workers <= 1) {
        for (int i = 0; i < n; i++)
            fn(i, ctx);

        return;
    }

    Task *jobs = temporary(n, sizeof(Task));
    atomic_bool stopped = false;
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers)

    for (int i = 0; i < n; i++) {
        if (atomic_load(&stopped))
            continue;

        Block *parent = head;
        const atomic_bool *outer = group_failed;

        group_failed = &stopped;
        head = NULL;
        Task *job = jobs + i;

        job->fn = fn;
        job->context = ctx;
        job->index = i;
        // Only report the cause, even when other workers notice it first
        // in a tile fetch or a correlation batch.
        if (!call(start_task, job) && !atomic_exchange(&stopped, true)) {
            memcpy(job->error, reason, sizeof reason);
            job->abandoned = abandoned;
        }

        group_failed = outer;
        job->tail = head;
        head = parent;
    }

    const Task *failed = NULL;

    for (int i = 0; i < n; i++) {
        Task *job = jobs + i;

        if (job->error[0] && !failed)
            failed = job;

        if (!job->tail)
            continue;

        Block *first = job->tail;

        while (first->previous)
            first = first->previous;

        first->previous = head;
        if (head)
            head->next = first;

        head = job->tail;
    }

    if (failed && failed->abandoned)
        abandon(failed->error);

    if (failed)
        reject("%s", failed->error);

    discard(jobs);
}

void add_match(Matches *m, Point p, Point d) {
    if (m->n == m->cap) {
        if (m->cap > 100000000)
            reject("too many controls");

        m->cap = m->cap ? m->cap * 2 : 128;
        Match *fresh = temporary((size_t)m->cap, sizeof(Match));

        if (m->a)
            memcpy(fresh, m->a, sizeof(Match) * (size_t)m->n);

        discard(m->a);
        m->a = fresh;
    }

    m->a[m->n++] = (Match){p, d};
}
