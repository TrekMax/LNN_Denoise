#include <stdint.h>
#include <string.h>

#define HOST_FEATURES 42
#define HOST_BANDS 22

typedef void (*host_infer_callback_t)(const int8_t *input, int8_t *output);

static host_infer_callback_t g_infer_callback;

void host_set_infer_callback(host_infer_callback_t callback)
{
    g_infer_callback = callback;
}

void npu_infer(unsigned char *input, signed char *output)
{
    if (g_infer_callback == 0) {
        memset(output, 0, HOST_BANDS);
        return;
    }
    g_infer_callback((const int8_t *)input, (int8_t *)output);
}
