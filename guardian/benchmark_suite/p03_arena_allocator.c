// ORBITS-B1-03: Cache-Aligned Arena Allocator with Slab Sub-Allocator (C11)
// Enforces 64-byte AVX-512/cache-line alignment, zero heap fragmentation, and O(1) allocation/reset.

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <assert.h>

#define CACHE_LINE_ALIGN 64
#define SLAB_OBJECT_SIZE 64
#define SLAB_CAPACITY    1024

typedef struct {
    uint8_t *raw_memory;
    uint8_t *aligned_buffer;
    size_t capacity;
    size_t offset;
    size_t peak_allocated;
} Arena;

typedef struct SlabNode {
    struct SlabNode *next;
} SlabNode;

typedef struct {
    SlabNode *free_list;
    uint8_t *slab_memory;
    size_t allocated_count;
    size_t capacity;
} SlabPool;

Arena arena_create(size_t size) {
    Arena a;
    a.capacity = size;
    a.offset = 0;
    a.peak_allocated = 0;
    // Over-allocate by 64 bytes to guarantee cache-line alignment
    a.raw_memory = (uint8_t*)malloc(size + CACHE_LINE_ALIGN);
    assert(a.raw_memory != NULL);

    uintptr_t raw_addr = (uintptr_t)a.raw_memory;
    uintptr_t aligned_addr = (raw_addr + CACHE_LINE_ALIGN - 1) & ~(CACHE_LINE_ALIGN - 1);
    a.aligned_buffer = (uint8_t*)aligned_addr;
    return a;
}

void* arena_alloc(Arena *a, size_t size, size_t alignment) {
    if (alignment == 0) alignment = sizeof(void*);
    uintptr_t current = (uintptr_t)(a->aligned_buffer + a->offset);
    uintptr_t aligned = (current + alignment - 1) & ~(alignment - 1);
    size_t needed = (aligned - (uintptr_t)a->aligned_buffer) + size;

    if (needed > a->capacity) {
        return NULL; // Out of Memory
    }

    a->offset = needed;
    if (needed > a->peak_allocated) {
        a->peak_allocated = needed;
    }
    return (void*)aligned;
}

void arena_reset(Arena *a) {
    a->offset = 0; // O(1) bulk reclamation
}

void arena_destroy(Arena *a) {
    free(a->raw_memory);
    a->raw_memory = NULL;
    a->aligned_buffer = NULL;
}

// Fixed-size Slab Sub-allocator built on Arena
SlabPool slab_create(Arena *arena, size_t num_objects) {
    SlabPool pool;
    pool.capacity = num_objects;
    pool.allocated_count = 0;
    pool.slab_memory = (uint8_t*)arena_alloc(arena, num_objects * SLAB_OBJECT_SIZE, CACHE_LINE_ALIGN);
    assert(pool.slab_memory != NULL);

    pool.free_list = NULL;
    for (size_t i = 0; i < num_objects; ++i) {
        SlabNode *node = (SlabNode*)(pool.slab_memory + i * SLAB_OBJECT_SIZE);
        node->next = pool.free_list;
        pool.free_list = node;
    }
    return pool;
}

void* slab_alloc(SlabPool *pool) {
    if (!pool->free_list) return NULL; // Exhausted
    SlabNode *node = pool->free_list;
    pool->free_list = node->next;
    pool->allocated_count++;
    return (void*)node;
}

void slab_free(SlabPool *pool, void *ptr) {
    assert(ptr != NULL);
    SlabNode *node = (SlabNode*)ptr;
    node->next = pool->free_list;
    pool->free_list = node;
    pool->allocated_count--;
}

int main() {
    printf("[*] Testing Cache-Aligned Arena Allocator & Slab Sub-Allocator...\n");
    Arena arena = arena_create(1024 * 1024); // 1 MB Arena

    // 1. Verify strict 64-byte alignment
    void *p1 = arena_alloc(&arena, 128, 64);
    assert(((uintptr_t)p1 % 64) == 0);

    void *p2 = arena_alloc(&arena, 256, 64);
    assert(((uintptr_t)p2 % 64) == 0);

    // 2. Test Slab Allocator
    SlabPool pool = slab_create(&arena, 256);
    void *obj1 = slab_alloc(&pool);
    void *obj2 = slab_alloc(&pool);
    assert(obj1 != NULL && obj2 != NULL);
    assert(((uintptr_t)obj1 % 64) == 0);

    slab_free(&pool, obj1);
    void *obj3 = slab_alloc(&pool);
    assert(obj3 == obj1); // Immediate L1 reuse

    printf("[+] Peak Memory Allocated: %zu bytes\n", arena.peak_allocated);
    arena_reset(&arena);
    assert(arena.offset == 0);

    arena_destroy(&arena);
    printf("[+] All C11 Memory Arena & Slab Tests Passed Successfully.\n");
    return 0;
}
