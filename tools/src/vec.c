#include "vec.h"

#include <stdint.h>

static int vector_reserve(vec_t *v)
{
    if (v == NULL || v->elem_size == 0 || v->size > v->capacity)
        return -1;

    if (v->size < v->capacity)
        return 0;

    if (v->capacity > SIZE_MAX / 2)
        return -1;

    vec_size_t new_capacity =
        v->capacity == 0 ? 8 : v->capacity * 2;

    if (new_capacity > SIZE_MAX / v->elem_size)
        return -1;

    void *new_data = realloc(v->data, new_capacity * v->elem_size);
    if (new_data == NULL)
        return -1;

    v->data = new_data;
    v->capacity = new_capacity;
    return 0;
}

vec_t *vector_create_int(void)
{
    vec_t *v = malloc(sizeof(vec_t));
    if (v == NULL)
        return NULL;

    v->data = NULL;
    v->size = 0;
    v->capacity = 0;
    v->elem_size = sizeof(int);
    return v;
}

vec_t *vector_create_float(void)
{
    vec_t *v = malloc(sizeof(vec_t));
    if (v == NULL)
        return NULL;

    v->data = NULL;
    v->size = 0;
    v->capacity = 0;
    v->elem_size = sizeof(float);
    return v;
}

int vector_add_int(vec_t *v, int val)
{
    if (vector_reserve(v) != 0)
        return -1;

    ((int *)v->data)[v->size++] = val;
    return 0;
}

int vector_add_float(vec_t *v, float val)
{
    if (vector_reserve(v) != 0)
        return -1;

    ((float *)v->data)[v->size++] = val;
    return 0;
}

void vector_free(vec_t *v)
{
    if (v == NULL)
        return;

    free(v->data);
    free(v);
}

vec_size_t vector_size(vec_t *v)
{
    return v == NULL ? 0 : v->size;
}
