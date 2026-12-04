#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "matrix.h"

static double ms_diff(struct timespec a, struct timespec b) {
    return (b.tv_sec - a.tv_sec) * 1000.0 + (b.tv_nsec - a.tv_nsec) / 1e6;
}

int main(int argc, char *argv[]) {
    if (argc < 3) return 1;
    int threads = atoi(argv[2]);
    if (threads <= 0) return 1;
    TSparseMatrix *coo = read_coo_matrix(argv[1]);
    if (!coo) return 1;
    CSRMatrix *csr = coo_to_csr(coo);
    CSR5Matrix *c5 = csr_to_csr5(csr, CSR5_OMEGA, CSR5_SIGMA);
    double *x = malloc(c5->ncols * sizeof(double));
    double *y = calloc(c5->nrows, sizeof(double));
    for (unsigned int i = 0; i < c5->ncols; i++) x[i] = 1.0;
    int iters = 10;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int k = 0; k < iters; k++) csr5_spmv_parallel(c5, x, y, threads);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double spmv_ms = ms_diff(t0, t1) / iters;
    double gflops = (2.0 * c5->nnz) / (spmv_ms * 1e6);
    printf("PAR (%d threads) | %s | NNZ: %u | Tiles: %d | SpMV: %.4f ms | GFLOPS: %.4f | y[0]: %g\n",
           threads, argv[1], c5->nnz, c5->num_tiles, spmv_ms, gflops, y[0]);
    free(x); free(y); free_csr5_matrix(c5); free_csr_matrix(csr); free_sparse_matrix(coo);
    return 0;
}
