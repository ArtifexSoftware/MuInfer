#ifndef MUOCR_H
#define MUOCR_H
#include "muruntime.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct muocr muocr;
typedef struct muocr_result muocr_result;
enum { MUOCR_BGR = 0, MUOCR_RGB = 1 };

typedef struct muocr_image {
    const uint8_t *data;
    size_t bytes, width, height, stride;
    uint32_t format;
} muocr_image;

typedef struct muocr_line {
    int32_t xy[8];
    const char *text;
    size_t text_bytes;
    double det_score, rec_score;
} muocr_line;

/* All calls use MuRuntime v1 statuses. Borrow a verified MR_OCR_DET and
 * MR_OCR_REC pair from the same deployment. Retain the sessions and weights
 * until destroy. The UTF-8 character metadata is copied on success. */
int32_t muocr_v1_create(const mr_session *det, const mr_session *rec,
                        const char *characters, size_t bytes, muocr **out);
/* Thread-safe with distinct output slots. Supply initialized 8-bit packed
 * rows, top down, byte stride >= 3*width. Data lives through this call.
 * On success release the returned handle once, even for a blank image. */
int32_t muocr_v1_run(const muocr *reader, const muocr_image *image,
                     muocr_result **out);
/* View until result_destroy. Four clockwise pixel corners from top left.
 * Explicit UTF-8 length, no NUL terminator. Empty strings are retained.
 * For zero lines the view is NULL and count is zero. */
int32_t muocr_v1_lines(const muocr_result *result, const muocr_line **lines,
                       size_t *count);
int32_t muocr_v1_result_destroy(muocr_result *result);
/* The caller excludes concurrent use during destroy. Results remain valid. */
int32_t muocr_v1_destroy(muocr *reader);

#ifdef __cplusplus
}
#endif
#endif
