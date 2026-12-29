#ifndef ST_KERNELS_H
#define ST_KERNELS_H
#include <stddef.h>
void st_ukernel_4x8(size_t kc, const float *pa, const float *pb, float *tile);
#endif
