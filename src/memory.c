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
static _Thread_local jmp_buf failure;
static _Thread_local bool working;
static _Thread_local char reason[256];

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
    if (!working) {
        log_line("%s", reason);
        abort();
    }

    longjmp(failure, 1);
}

bool attempt(void (*fn)(void *), void *context) {
    if (working)
        abort();

    working = true;
    reason[0] = 0;
    volatile bool ok = false;

    if (setjmp(failure) == 0) {
        fn(context);
        ok = true;
    }

    rewind_work(NULL);
    working = false;

    return ok;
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
