#ifndef MURUNTIME_H
#define MURUNTIME_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* x86-64 and ARM64 C ABI, default calling convention. All lengths except weights_bytes
 * count elements. Scalar status values below are signed 32-bit integers. */
typedef struct mr_session mr_session;
typedef struct mr_tensor {
    float *data; /* contiguous, aligned FP32 */
    int32_t rank, dims[6], elements;
    void *reserved; /* initialize to NULL */
} mr_tensor;

enum {
    MR_OK = 0, MR_BORROWED = 1,
    MR_ARGUMENT = -1, MR_CPU = -2, MR_LIBRARY = -3, MR_MODEL = -4,
    MR_TENSOR = -5, MR_BUSY = -6, MR_KERNEL = -7, MR_PANIC = -8
};
enum {
    MR_MEDIUM_CNN = 0, MR_MEDIUM_GNN = 1, MR_TABLE = 2,
    MR_SMALL_CNN = 3, MR_SGC = 4, MR_OCR_DET = 5, MR_OCR_REC = 6
};

uint32_t mr_abi_version(void);
/* Optional v1 query. 0 = portable FP32, 1 = AVX2/FMA. Older builds require AVX2/FMA. */
uint32_t mr_v1_cpu_profile(void);
uint32_t mr_v1_cpu_supported(void);

/* Static built-in OCR contract, NULL for other plans. */
const char *mr_v1_ocr_abi(uint32_t plan);

/* Static built-in Stage 1 contract, NULL for other plans. */
const char *mr_v1_stage1_abi(uint32_t plan);

/* Static built-in Stage 2 contract, NULL for other plans. */
const char *mr_v1_stage2_abi(uint32_t plan);

/* Static built-in Table contract, NULL for other plans. */
const char *mr_v1_table_abi(uint32_t plan);

/* ViGraph page operations. See muruntime_page.h. */
uint32_t mr_v1_doc_abi(void);

/* engine: NULL for built-in models, or a trusted absolute UTF-8 path to
 * the matching C library for external kernels (including legacy OCR).
 * plan_abi: 64 hex digits from the approved pack contract. Both NUL terminated.
 * The host verifies pack identity and owns immutable, aligned weights until
 * session destruction. Use 1..1024 threads. Modes: CNN/GNN 0 reference or
 * 1 optimized, table 0 original/1 fused/2 Winograd/3 stream, OCR 0. */
int32_t mr_v1_session_create(const char *engine, uint32_t plan, const char *plan_abi,
                             const float *weights, size_t weights_bytes,
                             uint32_t threads, uint32_t mode, mr_session **out);

/* Pass trusted model features in pack order, including indices as FP32.
 * All buffers must cover the declared sizes and outputs must not overlap
 * inputs, weights or each other. Zero the output descriptors first.
 * OCR requires caller-allocated data and exact elements. Optimized CNN
 * supports the same after learning shapes. Otherwise leave both fields zero.
 * MR_OK: caller owns all output buffers. MR_BORROWED: read-only outputs stay
 * valid until mr_v1_result_release. Keep inputs alive until release.
 * A layout session accepts one outstanding run or result. OCR is reentrant.
 * Discard all outputs on error. */
int32_t mr_v1_run(mr_session *session, const mr_tensor *inputs, size_t input_count,
                  mr_tensor *outputs, size_t output_count);
/* Call exactly once for each MR_BORROWED result on this session. */
int32_t mr_v1_result_release(mr_session *session);
/* The caller must exclude concurrent calls and drop all views before close.
 * MR_BUSY leaves the session alive. Never reuse a successfully closed handle. */
int32_t mr_v1_session_destroy(mr_session *session);

#ifdef __cplusplus
}
#endif
#endif
