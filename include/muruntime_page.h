#ifndef MURUNTIME_PAGE_H
#define MURUNTIME_PAGE_H

#include "muruntime.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ViGraph host ABI 1. All arrays are contiguous and naturally aligned.
 * The caller owns storage and guarantees the indicated lengths. Inputs
 * must remain readable, outputs writable and disjoint from all other
 * buffers through return. Empty arrays may use NULL. All functions return
 * a negative MR_* status on failure and zero unless documented otherwise.
 * n and line counts are at most 46340. e counts directed edges in [2,e].
 * Rectangles are [n,4] in left, top, right, bottom order. Threads 1..1024.
 */

/* BGR8 [h,w,3] to normalized [side,side]. side is 250 or 200. */
int32_t mr_v1_doc_image(const uint8_t *src, int32_t w, int32_t h,
                        float *out, int32_t side);
/* BGR8 [pixels,3] to gray [pixels]. trunc is 0 for rounded or 1 for truncated. */
int32_t mr_v1_doc_gray(const uint8_t *src, int32_t pixels,
                       uint8_t *out, int32_t trunc);
/* n zero-terminated strings of class bytes 10..32, output [n,42]. */
int32_t mr_v1_doc_text(const uint8_t *codes, int32_t length,
                       int32_t n, float *out);

/* src and boxes may coincide. k in 0..8. Return key count in a buffer
 * of (7+4*k)*n. Keys encode min(i,j)*n+max(i,j). ties[n] flags top-k
 * boundary ties for host ordering. dist and index are [4,n]. */
int32_t mr_v1_doc_graph(const float *src, const float *boxes, int32_t n,
                        float gap, int32_t limit, int32_t k, float overlap,
                        int32_t *keys, uint8_t *ties, float *dist,
                        int32_t *index, int32_t threads);
/* Return margin [n,4] and features [n,4,18]. Apply FP32 log to the
 * last two columns of each six-feature block in the host. */
int32_t mr_v1_doc_geometry(int32_t n, const float *boxes, const float *dist,
                           const int32_t *index, float w, float h,
                           float *margin, float *features);
/* Table features [e,14]. Apply FP32 log to columns 6 and 7 in the host. */
int32_t mr_v1_doc_table_edges(int32_t n, int32_t e, const float *boxes,
                              const int64_t *edges, float *out);
/* Union rectangles [e,4]. */
int32_t mr_v1_doc_union(int32_t n, int32_t e, const float *boxes,
                        const int64_t *edges, float *out);
/* SGC neighbors [n,width]. Supply maximum outgoing degree, at least one.
 * Returns the maximum distinct degree, at least one. Padding is -1. */
int32_t mr_v1_doc_neighbors(int32_t n, int32_t e, const int64_t *edges,
                            int32_t width, int64_t *out);

/* Return layout group count. pred[e], classes[n] in 0..10, priority[11].
 * Outputs membership[n], votes[n,2] (winner, tie class or -1), rects[n,4]. */
int32_t mr_v1_doc_groups(int32_t n, int32_t e, const int64_t *edges,
                         const int64_t *pred, const int64_t *classes,
                         const int32_t *priority, const float *boxes,
                         int32_t *membership, int32_t *votes, float *rects);
/* m sorted unique undirected links with left < right. Output labels[n]. */
int32_t mr_v1_doc_cluster(int32_t n, int32_t m, const int32_t *left,
                          const int32_t *right, const double *sums,
                          const double *counts, double threshold, int64_t *labels);
/* Return cell count g. Forward pairs sorted, followed by their reverses.
 * prob[e,4], spans[2,n], thresholds[3]. Outputs membership[n], rects[n,4],
 * labels[2,n] and medians[2,n]. Only the first g rows of rects and first
 * g columns of labels and medians are used. */
int32_t mr_v1_doc_cells(int32_t n, int32_t e, const float *boxes,
                        const int64_t *edges, const double *prob,
                        const int64_t *spans, const double *thresholds,
                        int32_t *membership, float *rects, int64_t *labels,
                        int64_t *medians);
/* n nodes against m>0 lines. Output best[n] and >=50% coverage flags[n]. */
int32_t mr_v1_doc_lines(int32_t n, int32_t m, const float *nodes,
                        const float *lines, int64_t *best,
                        uint8_t *covered, int32_t threads);

#ifdef __cplusplus
}
#endif
#endif
