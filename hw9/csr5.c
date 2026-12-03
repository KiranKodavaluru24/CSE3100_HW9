#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "matrix.h"

/* Binary search to find the row index containing element idx */
static int find_row_for_nnz(const int *row_ptr, int nrows, int idx) {
    int low = 0, high = nrows;
    while (low < high) {
        int mid = low + (high - low) / 2;
        if (row_ptr[mid + 1] <= idx) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

/* --- COO to CSR --- */
CSRMatrix *coo_to_csr(const TSparseMatrix *coo) {
    if (!coo) return NULL;

    CSRMatrix *csr = malloc(sizeof(CSRMatrix));
    csr->nrows = coo->nrows;
    csr->ncols = coo->ncols;
    csr->nnz = coo->nnz;
    csr->row_ptr = calloc(coo->nrows + 1, sizeof(int));
    csr->col_idx = malloc(coo->nnz * sizeof(int));
    csr->val = malloc(coo->nnz * sizeof(double));

    for (unsigned int i = 0; i < coo->nnz; i++) {
        csr->row_ptr[coo->elements[i].r + 1]++;
    }
    for (unsigned int i = 0; i < coo->nrows; i++) {
        csr->row_ptr[i + 1] += csr->row_ptr[i];
    }

    int *cursor = malloc(coo->nrows * sizeof(int));
    memcpy(cursor, csr->row_ptr, coo->nrows * sizeof(int));

    for (unsigned int i = 0; i < coo->nnz; i++) {
        int r = coo->elements[i].r;
        int pos = cursor[r]++;
        csr->col_idx[pos] = coo->elements[i].c;
        csr->val[pos] = coo->elements[i].val;
    }

    free(cursor);
    return csr;
}

void free_csr_matrix(CSRMatrix *csr) {
    if (!csr) return;
    free(csr->row_ptr);
    free(csr->col_idx);
    free(csr->val);
    free(csr);
}

/* --- CSR to CSR5 --- */
CSR5Matrix *csr_to_csr5(const CSRMatrix *csr, int omega, int sigma) {
    if (!csr || omega <= 0 || sigma <= 0 || sigma > 32) return NULL;

    CSR5Matrix *c5 = malloc(sizeof(CSR5Matrix));
    int tile_size = omega * sigma;
    c5->nrows = csr->nrows;
    c5->ncols = csr->ncols;
    c5->nnz = csr->nnz;
    c5->omega = omega;
    c5->sigma = sigma;
    c5->num_tiles = (int)(csr->nnz / tile_size);
    c5->tail_start = c5->num_tiles * tile_size;

    c5->row_ptr = malloc((csr->nrows + 1) * sizeof(int));
    memcpy(c5->row_ptr, csr->row_ptr, (csr->nrows + 1) * sizeof(int));

    c5->col_idx = malloc(csr->nnz * sizeof(int));
    c5->val = malloc(csr->nnz * sizeof(double));

    c5->tile_ptr = malloc((c5->num_tiles + 1) * sizeof(int));
    c5->tile_desc.bit_flag = calloc((size_t)c5->num_tiles * omega, sizeof(uint32_t));
    c5->tile_desc.y_offset = calloc((size_t)c5->num_tiles * omega, sizeof(int));
    c5->tile_desc.seg_offset = calloc((size_t)c5->num_tiles * omega, sizeof(int));
    c5->calibrator = calloc(c5->num_tiles > 0 ? c5->num_tiles : 1, sizeof(double));

    /* 1. Compute tile_ptr (starting row of each tile) */
    for (int t = 0; t < c5->num_tiles; t++) {
        c5->tile_ptr[t] = find_row_for_nnz(csr->row_ptr, csr->nrows, t * tile_size);
    }
    c5->tile_ptr[c5->num_tiles] = (c5->tail_start < (int)csr->nnz)
        ? find_row_for_nnz(csr->row_ptr, csr->nrows, c5->tail_start)
        : (int)csr->nrows;

    /* 2. Build bit_flag, y_offset, seg_offset, and transpose each tile (AoSoA) */
    for (int t = 0; t < c5->num_tiles; t++) {
        int base = t * tile_size;
        int start_row = c5->tile_ptr[t];

        /* Mark row boundaries in bit_flag and transpose col_idx/val */
        for (int w = 0; w < omega; w++) {
            uint32_t flags = 0;
            for (int s = 0; s < sigma; s++) {
                int orig_idx = base + w * sigma + s;
                int trans_idx = base + s * omega + w;

                c5->col_idx[trans_idx] = csr->col_idx[orig_idx];
                c5->val[trans_idx] = csr->val[orig_idx];

                int cur_row = find_row_for_nnz(csr->row_ptr, csr->nrows, orig_idx);
                if (orig_idx == base || orig_idx == csr->row_ptr[cur_row]) {
                    flags |= (1u << s);
                }
            }
            c5->tile_desc.bit_flag[t * omega + w] = flags;
        }

        /* Compute y_offset and seg_offset per lane */
        int local_row_count = 0;
        for (int w = 0; w < omega; w++) {
            int first_idx = base + w * sigma;
            int first_row = find_row_for_nnz(csr->row_ptr, csr->nrows, first_idx);
            c5->tile_desc.y_offset[t * omega + w] = first_row - start_row;

            uint32_t flags = c5->tile_desc.bit_flag[t * omega + w];
            int segs = 0;
            for (int s = 0; s < sigma; s++) {
                if (flags & (1u << s)) segs++;
            }
            local_row_count += segs;
            c5->tile_desc.seg_offset[t * omega + w] = (flags == 0) ? 1 : 0;
        }
        (void)local_row_count;
    }

    /* 3. Copy remaining tail elements untransposed */
    for (unsigned int i = (unsigned int)c5->tail_start; i < csr->nnz; i++) {
        c5->col_idx[i] = csr->col_idx[i];
        c5->val[i] = csr->val[i];
    }

    return c5;
}

void free_csr5_matrix(CSR5Matrix *c5) {
    if (!c5) return;
    free(c5->row_ptr);
    free(c5->col_idx);
    free(c5->val);
    free(c5->tile_ptr);
    free(c5->tile_desc.bit_flag);
    free(c5->tile_desc.y_offset);
    free(c5->tile_desc.seg_offset);
    free(c5->calibrator);
    free(c5);
}

/* --- CSR5 Tile Processing Kernel --- */
static void process_csr5_tile(const CSR5Matrix *A, const double *x, double *y, int t) {
    int omega = A->omega;
    int sigma = A->sigma;
    int base = t * omega * sigma;
    int start_row = A->tile_ptr[t];

    double lane_sum[CSR5_OMEGA];
    int lane_first_row[CSR5_OMEGA];
    int lane_has_complete[CSR5_OMEGA];

    for (int w = 0; w < omega; w++) {
        uint32_t flags = A->tile_desc.bit_flag[t * omega + w];
        int row = start_row + A->tile_desc.y_offset[t * omega + w];
        double sum = 0.0;
        int started_new = 0;
        lane_first_row[w] = row;
        lane_has_complete[w] = 0;

        for (int s = 0; s < sigma; s++) {
            int trans_idx = base + s * omega + w;
            double prod = A->val[trans_idx] * x[A->col_idx[trans_idx]];

            if (flags & (1u << s)) {
                if (started_new) {
                    y[row] += sum;
                    row++;
                } else if (s > 0) {
                    /* Partial sum for row continuing from previous lane/tile */
                    lane_sum[w] = sum;
                    lane_has_complete[w] = 1;
                    row++;
                }
                sum = prod;
                started_new = 1;
            } else {
                sum += prod;
            }
        }

        if (started_new) {
            y[row] += sum;
            if (!lane_has_complete[w]) {
                lane_sum[w] = 0.0;
            }
        } else {
            lane_sum[w] = sum;
        }
    }

    /* Flush cross-lane partial sums */
    for (int w = 0; w < omega; w++) {
        if (lane_sum[w] != 0.0) {
            y[lane_first_row[w]] += lane_sum[w];
        }
    }
}

/* --- Sequential CSR5 SpMV --- */
void csr5_spmv_sequential(const CSR5Matrix *A, const double *x, double *y) {
    if (!A || !x || !y) return;
    memset(y, 0, A->nrows * sizeof(double));

    for (int t = 0; t < A->num_tiles; t++) {
        process_csr5_tile(A, x, y, t);
    }

    /* Process remainder tail in standard CSR */
    for (unsigned int i = (unsigned int)A->tail_start; i < A->nnz; i++) {
        int r = find_row_for_nnz(A->row_ptr, A->nrows, (int)i);
        y[r] += A->val[i] * x[A->col_idx[i]];
    }
}

/* --- Parallel CSR5 SpMV --- */
typedef struct {
    const CSR5Matrix *A;
    const double *x;
    double *local_y;
    int start_tile;
    int end_tile;
} CSR5ThreadData;

static void *csr5_worker(void *arg) {
    CSR5ThreadData *td = (CSR5ThreadData *)arg;
    for (int t = td->start_tile; t < td->end_tile; t++) {
        process_csr5_tile(td->A, td->x, td->local_y, t);
    }
    return NULL;
}

void csr5_spmv_parallel(const CSR5Matrix *A, const double *x, double *y, int num_threads) {
    if (!A || !x || !y || num_threads <= 0) return;
    memset(y, 0, A->nrows * sizeof(double));

    if (A->num_tiles == 0) {
        csr5_spmv_sequential(A, x, y);
        return;
    }

    pthread_t *threads = malloc(num_threads * sizeof(pthread_t));
    CSR5ThreadData *td = malloc(num_threads * sizeof(CSR5ThreadData));

    int tiles_per_thread = A->num_tiles / num_threads;
    int rem = A->num_tiles % num_threads;
    int cur = 0;

    for (int i = 0; i < num_threads; i++) {
        td[i].A = A;
        td[i].x = x;
        td[i].local_y = calloc(A->nrows, sizeof(double));
        td[i].start_tile = cur;
        cur += tiles_per_thread + (i < rem ? 1 : 0);
        td[i].end_tile = cur;
        pthread_create(&threads[i], NULL, csr5_worker, &td[i]);
    }

    for (int i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
        for (unsigned int r = 0; r < A->nrows; r++) {
            y[r] += td[i].local_y[r];
        }
        free(td[i].local_y);
    }

    /* Process remainder tail */
    for (unsigned int i = (unsigned int)A->tail_start; i < A->nnz; i++) {
        int r = find_row_for_nnz(A->row_ptr, A->nrows, (int)i);
        y[r] += A->val[i] * x[A->col_idx[i]];
    }

    free(threads);
    free(td);
}