// main_seq.c
#include <stdio.h>
#include <stdlib.h>
#include "matrix.h"

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <matrix_file.mtx>\n", argv[0]);
        return 1;
    }

    TSparseMatrix *A_coo = read_coo_matrix(argv[1]);
    if (!A_coo) {
        fprintf(stderr, "Error loading matrix %s\n", argv[1]);
        return 1;
    }

    CSRMatrix *A_csr = coo_to_csr(A_coo);
    CSR5Matrix *A_csr5 = csr_to_csr5(A_csr, CSR5_OMEGA, CSR5_SIGMA);

    double *x = malloc(A_csr5->ncols * sizeof(double));
    double *y = calloc(A_csr5->nrows, sizeof(double));
    for (unsigned int i = 0; i < A_csr5->ncols; i++) x[i] = 1.0;

    csr5_spmv_sequential(A_csr5, x, y);

    printf("Sequential CSR5 SpMV complete. Tiles: %d, y[0]: %g\n", A_csr5->num_tiles, y[0]);

    free(x);
    free(y);
    free_csr5_matrix(A_csr5);
    free_csr_matrix(A_csr);
    free_sparse_matrix(A_coo);

    return 0;
}