#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef void* fuseir_handle_t;
fuseir_handle_t fuseir_compile_json(const char* json_str, int fuse, int jit, int threads);
int64_t fuseir_output_numel(fuseir_handle_t handle);
int fuseir_run(fuseir_handle_t handle, int num_inputs, const char** names, const float** data_ptrs, const int64_t* numels, float* out_ptr, int64_t out_numel);
int fuseir_last_stats(fuseir_handle_t handle, double* time_ms, size_t* allocs, size_t* peak_bytes, size_t* traffic_bytes);
void fuseir_measure_ceilings(int threads, double* peak_gflops, double* peak_gb_per_s);
void fuseir_destroy(fuseir_handle_t handle);
#ifdef __cplusplus
}
#endif