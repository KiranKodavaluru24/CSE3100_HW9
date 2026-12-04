#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>
#include "matrix.h"

#define EPSILON 1e-7

static int check_vec(const double *ref, const double *got, unsigned int n, const char *name) {
    double max_err = 0.0;
    for (unsigned int i = 0; i < n; i++) {
        double d = fabs(ref[i] - got[i]);
        if (d > max_err) max_err = d;
        if (d > EPSILON) {
            fprintf(stderr, "[FAIL] %s row %u: ref=%g got=%g\n", name, i, ref[i], got[i]);
            return 0;
        }
    }
    printf("[PASS] %s (max_err=%e)\n", name, max_err);
    return 1;
}

int main(int argc, char *argv[]) {
    if (argc < 3) return EXIT_FAILURE;
    int threads = atoi(argv[2]);
    if (threads <= 0) return EXIT_FAILURE;
    TSparseMatrix *coo = read_coo_matrix(argv[1]);
    if (!coo) return EXIT_FAILURE;
    CSRMatrix *csr = coo_to_csr(coo);
    CSR5Matrix *c5 = csr_to_csr5(csr, CSR5_OMEGA, CSR5_SIGMA);
    double *x = malloc(csr->ncols * sizeof(double));
    double *y_ref = calloc(csr->nrows, sizeof(double));
    double *y_seq = calloc(csr->nrows, sizeof(double));
    double *y_par = calloc(csr->nrows, sizeof(double));
    for (unsigned int i = 0; i < csr->ncols; i++) x[i] = 1.0;
    for (unsigned int r = 0; r < csr->nrows; r++) {
        double s = 0.0;
        for (int j = csr->row_ptr[r]; j < csr->row_ptr[r + 1]; j++) s += csr->val[j] * x[csr->col_idx[j]];
        y_ref[r] = s;
    }
    csr5_spmv_sequential(c5, x, y_seq);
    csr5_spmv_parallel(c5, x, y_par, threads);
    int ok = check_vec(y_ref, y_seq, csr->nrows, "SEQ") && check_vec(y_ref, y_par, csr->nrows, "PAR");
    free(x); free(y_ref); free(y_seq); free(y_par);
    free_csr5_matrix(c5); free_csr_matrix(csr); free_sparse_matrix(coo);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
