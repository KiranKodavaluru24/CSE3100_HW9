// main_par.c
#include <stdio.h>
#include <stdlib.h>
#include "matrix.h"

int main(int argc, char *argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <matrix_file.mtx> <num_threads>\n", argv[0]);
        return 1;
    }

    TSparseMatrix *A = read_coo_matrix(argv[1]);
    if (!A) {
        fprintf(stderr, "Error loading matrix %s\n", argv[1]);
        return 1;
    }

    int num_threads = atoi(argv[2]);
    if (num_threads <= 0) {
        fprintf(stderr, "Invalid number of threads: %d\n", num_threads);
        free_sparse_matrix(A);
        return 1;
    }

    // Benchmark typically multiplies the matrix by itself (A * A)
    TSparseMatrix *C = spmm_parallel(A, A, num_threads);
    if (!C) {
        fprintf(stderr, "Parallel SpMM failed\n");
        free_sparse_matrix(A);
        return 1;
    }

    printf("Parallel SpMM complete using %d threads. Result nnz: %d\n", num_threads, C->nnz);

    free_sparse_matrix(A);
    free_sparse_matrix(C);

    return 0;
}