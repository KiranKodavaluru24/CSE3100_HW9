#ifndef __SPARSE_MATRIX_H__
#define __SPARSE_MATRIX_H__

#include <stdint.h>

typedef struct {
    int r;          // Row index
    int c;          // Column index
    double val;     // Matrix entry value
} COOElement;

typedef struct Matrix {
    unsigned int nrows;
    unsigned int ncols;
    unsigned int nnz;
    COOElement *elements;
} TSparseMatrix;

/* --- CSR Format --- */
typedef struct {
    unsigned int nrows;
    unsigned int ncols;
    unsigned int nnz;
    int *row_ptr;       // Size: nrows + 1
    int *col_idx;       // Size: nnz
    double *val;        // Size: nnz
} CSRMatrix;

/* --- CSR5 Format --- */
#define CSR5_OMEGA 4    // Tile width (SIMD/lane width)
#define CSR5_SIGMA 16   // Tile height (elements per lane)

typedef struct {
    uint32_t *bit_flag;     // Size: num_tiles * omega (1 bit per element, sigma <= 32)
    int *y_offset;          // Size: num_tiles * omega
    int *seg_offset;        // Size: num_tiles * omega
} CSR5TileDesc;

typedef struct {
    unsigned int nrows;
    unsigned int ncols;
    unsigned int nnz;
    int omega;
    int sigma;
    int num_tiles;          // Number of full (omega * sigma) tiles
    int tail_start;         // Starting nnz index of remainder elements

    int *row_ptr;           // Original CSR row_ptr (used for tail & row lookups)
    int *col_idx;           // Transposed within each tile (AoSoA)
    double *val;            // Transposed within each tile (AoSoA)

    int *tile_ptr;          // Size: num_tiles + 1 (starting row index of each tile)
    CSR5TileDesc tile_desc; // Partition descriptors
    double *calibrator;     // Size: num_tiles (partial sums for cross-tile rows)
} CSR5Matrix;

/* Existing COO / SpMM APIs */
TSparseMatrix *read_coo_matrix(const char *filename);
void free_sparse_matrix(TSparseMatrix *m);
TSparseMatrix *spmm_sequential(TSparseMatrix *A, TSparseMatrix *B);
TSparseMatrix *spmm_parallel(TSparseMatrix *A, TSparseMatrix *B, int num_threads);

/* New CSR & CSR5 APIs */
CSRMatrix *coo_to_csr(const TSparseMatrix *coo);
void free_csr_matrix(CSRMatrix *csr);

CSR5Matrix *csr_to_csr5(const CSRMatrix *csr, int omega, int sigma);
void free_csr5_matrix(CSR5Matrix *csr5);

void csr5_spmv_sequential(const CSR5Matrix *A, const double *x, double *y);
void csr5_spmv_parallel(const CSR5Matrix *A, const double *x, double *y, int num_threads);

#endif