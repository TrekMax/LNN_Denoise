#ifndef DENOISE_LNN_HOST_HEAP_H
#define DENOISE_LNN_HOST_HEAP_H

#include <stdlib.h>

static inline void *pvPortMalloc(size_t size)
{
    return malloc(size);
}

static inline void vPortFree(void *ptr)
{
    free(ptr);
}

#endif
