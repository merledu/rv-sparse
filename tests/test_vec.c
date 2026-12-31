#include "vec.h"

#include <stdio.h>
#include <stdlib.h>

void *__real_malloc(size_t size);
void *__real_realloc(void *ptr, size_t size);

static volatile int fail_next_malloc;
static volatile int fail_next_realloc;

void *__wrap_malloc(size_t size)
{
    if (fail_next_malloc) {
        fail_next_malloc = 0;
        return NULL;
    }
    return __real_malloc(size);
}

void *__wrap_realloc(void *ptr, size_t size)
{
    if (fail_next_realloc) {
        fail_next_realloc = 0;
        return NULL;
    }
    return __real_realloc(ptr, size);
}

#define CHECK(condition, message) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL: %s\n", message); \
        return 1; \
    } \
} while (0)

int main(void)
{
    fail_next_malloc = 1;
    CHECK(vector_create_int() == NULL,
          "int vector creation handles malloc failure");

    fail_next_malloc = 1;
    CHECK(vector_create_float() == NULL,
          "float vector creation handles malloc failure");

    vec_t *v = vector_create_int();
    CHECK(v != NULL, "int vector creation");

    for (int i = 0; i < 8; i++)
        CHECK(vector_add_int(v, i) == 0, "fill int vector");

    fail_next_realloc = 1;
    CHECK(vector_add_int(v, 42) == -1,
          "int insertion handles realloc failure");
    CHECK(vector_size(v) == 8,
          "failed int insertion preserves size");
    CHECK(((int *)v->data)[7] == 7,
          "failed int insertion preserves existing data");

    CHECK(vector_add_int(v, 42) == 0,
          "int insertion succeeds after allocation failure");
    CHECK(vector_size(v) == 9, "int vector size after retry");
    CHECK(((int *)v->data)[8] == 42, "int vector stores correct value");
    vector_free(v);

    v = vector_create_float();
    CHECK(v != NULL, "float vector creation");

    for (int i = 0; i < 8; i++)
        CHECK(vector_add_float(v, (float)i) == 0, "fill float vector");

    fail_next_realloc = 1;
    CHECK(vector_add_float(v, 3.5f) == -1,
          "float insertion handles realloc failure");
    CHECK(vector_size(v) == 8,
          "failed float insertion preserves size");
    CHECK(((float *)v->data)[7] == 7.0f,
          "failed float insertion preserves existing data");

    CHECK(vector_add_float(v, 3.5f) == 0,
          "float insertion succeeds after allocation failure");
    CHECK(vector_size(v) == 9, "float vector size after retry");
    CHECK(((float *)v->data)[8] == 3.5f,
          "float vector stores correct value");
    vector_free(v);

    vector_free(NULL);

    puts("test_vec: PASS");
    return 0;
}
