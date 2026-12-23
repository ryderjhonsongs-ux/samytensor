#define _POSIX_C_SOURCE 200809L
#include "samytensor.h"
#include <stdlib.h>
#include <string.h>

static size_t align_up(size_t offset, size_t align) {
    size_t mask = align - 1;
    return (offset + mask) & ~mask;
}

ST_Arena *st_arena_create(size_t capacity_bytes) {
    if (capacity_bytes == 0) return NULL;
    ST_Arena *arena = (ST_Arena *)malloc(sizeof(ST_Arena));
    if (!arena) return NULL;

    void *ptr = NULL;
    if (posix_memalign(&ptr, 16, capacity_bytes) != 0 || !ptr) {
        free(arena);
        return NULL;
    }

    arena->buf  = (uint8_t *)ptr;
    arena->cap  = capacity_bytes;
    arena->used = 0;
    return arena;
}

void *st_arena_alloc(ST_Arena *arena, size_t bytes, size_t align) {
    if (!arena || bytes == 0) return NULL;
    if (align < 16) align = 16;

    size_t offset = align_up(arena->used, align);
    if (offset > arena->cap || bytes > arena->cap - offset) return NULL;

    void *out = arena->buf + offset;
    arena->used = offset + bytes;
    memset(out, 0, bytes);
    return out;
}

void st_arena_reset(ST_Arena *arena) {
    if (arena) arena->used = 0;
}

void st_arena_free(ST_Arena *arena) {
    if (!arena) return;
    free(arena->buf);
    free(arena);
}

size_t st_arena_used(const ST_Arena *arena) { return arena ? arena->used : 0; }
size_t st_arena_cap(const ST_Arena *arena)  { return arena ? arena->cap : 0; }
