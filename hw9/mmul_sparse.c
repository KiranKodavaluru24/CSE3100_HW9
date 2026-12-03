#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include "matrix.h"
#include "mmio.h"

/* Ingestion engine utilizing the official NIST Matrix Market Library */
TSparseMatrix *read_coo_matrix(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) {
        perror("Failed to open matrix file");
        return NULL;
    }

    MM_typecode matcode;
    if (mm_read_banner(f, &matcode) != 0) {
        fprintf(stderr, "Could not process Matrix Market banner.\n");
        fclose(f);
        return NULL;
    }

    if (!mm_is_matrix(matcode) || !mm_is_coordinate(matcode) || !mm_is_real(matcode)) {
        fprintf(stderr, "Unsupported matrix type. Must be a real, coordinate matrix.\n");
        fclose(f);
        return NULL;
    }

    int M, N, nz;
    if (mm_read_mtx_crd_size(f, &M, &N, &nz) != 0) {
        fprintf(stderr, "Failed to parse matrix dimension size tokens.\n");
        fclose(f);
        return NULL;
    }

    TSparseMatrix *matrix = malloc(sizeof(TSparseMatrix));
    if (!matrix) return NULL;
    
    matrix->nrows = M;
    matrix->ncols = N;
    matrix->nnz = nz;
    matrix->elements = malloc(nz * sizeof(COOElement));
    if (!matrix->elements) {
        free(matrix);
        fclose(f);
        return NULL;
    }

    for (int i = 0; i < nz; i++) {
        int row, col;
        double value;
        if (fscanf(f, "%d %d %lg\n", &row, &col, &value) != 3) {
            fprintf(stderr, "Error parsing element line %d\n", i);
            free(matrix->elements);
            free(matrix);
            fclose(f);
            return NULL;
        }
        matrix->elements[i].r = row - 1;
        matrix->elements[i].c = col - 1;
        matrix->elements[i].val = value;
    }

    fclose(f);
    return matrix;
}

void free_sparse_matrix(TSparseMatrix *m) {
    if (m) {
        if (m->elements) free(m->elements);
        free(m);
    }
}

/* Pseudo-CSR converter helper required for both sequential and parallel */
void build_pseudo_csr(TSparseMatrix *M, int **row_ptr_out, COOElement **csr_out) {
    int *row_counts = calloc(M->nrows, sizeof(int));
    for (int i = 0; i < M->nnz; i++) {
        row_counts[M->elements[i].r]++;
    }
    
    int *row_ptr = malloc((M->nrows + 1) * sizeof(int));
    row_ptr[0] = 0;
    for (int i = 0; i < M->nrows; i++) {
        row_ptr[i + 1] = row_ptr[i] + row_counts[i];
    }
    
    int *current_ptr = malloc(M->nrows * sizeof(int));
    for (int i = 0; i < M->nrows; i++) {
        current_ptr[i] = row_ptr[i];
    }
    
    COOElement *csr = malloc(M->nnz * sizeof(COOElement));
    for (int i = 0; i < M->nnz; i++) {
        int r = M->elements[i].r;
        csr[current_ptr[r]++] = M->elements[i];
    }
    
    free(row_counts);
    free(current_ptr);
    *row_ptr_out = row_ptr;
    *csr_out = csr;
}

/* Sequential SpMM baseline */
TSparseMatrix *spmm_sequential(TSparseMatrix *A, TSparseMatrix *B) {
    if (A == NULL || B == NULL || A->ncols != B->nrows) return NULL;

    int *A_row_ptr;
    COOElement *A_csr;
    build_pseudo_csr(A, &A_row_ptr, &A_csr);

    int *B_row_ptr;
    COOElement *B_csr;
    build_pseudo_csr(B, &B_row_ptr, &B_csr);

    double *accumulator = calloc(B->ncols, sizeof(double));
    int cap = 1024;
    COOElement *temp_C = malloc(cap * sizeof(COOElement));
    int nnz = 0;

    for (int i = 0; i < A->nrows; i++) {
        int a_start = A_row_ptr[i];
        int a_end = A_row_ptr[i + 1];
        
        for (int p = a_start; p < a_end; p++) {
            int k = A_csr[p].c;
            double val_A = A_csr[p].val;
            
            int b_start = B_row_ptr[k];
            int b_end = B_row_ptr[k + 1];
            
            for (int q = b_start; q < b_end; q++) {
                int j = B_csr[q].c;
                accumulator[j] += val_A * B_csr[q].val;
            }
        }
        
        for (int j = 0; j < B->ncols; j++) {
            if (accumulator[j] != 0.0) {
                if (nnz >= cap) {
                    cap *= 2;
                    temp_C = realloc(temp_C, cap * sizeof(COOElement));
                }
                temp_C[nnz].r = i;
                temp_C[nnz].c = j;
                temp_C[nnz].val = accumulator[j];
                nnz++;
                accumulator[j] = 0.0;
            }
        }
    }

    free(accumulator);
    free(A_row_ptr);
    free(A_csr);
    free(B_row_ptr);
    free(B_csr);

    TSparseMatrix *C = malloc(sizeof(TSparseMatrix));
    C->nrows = A->nrows;
    C->ncols = B->ncols;
    C->nnz = nnz;
    C->elements = temp_C;

    return C;
}


/* --- Parallel SpMM Structures and Helpers --- */
typedef struct {
    int start_row;
    int end_row;
    int ncols;
    int *A_row_ptr;
    COOElement *A_csr;
    int *B_row_ptr;
    COOElement *B_csr;
    COOElement *local_C;
    int local_cap;
    int local_nnz;
} ThreadData;

void *spmm_worker(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    double *accumulator = calloc(td->ncols, sizeof(double));
    td->local_cap = 1024;
    td->local_C = malloc(td->local_cap * sizeof(COOElement));
    td->local_nnz = 0;

    for (int i = td->start_row; i < td->end_row; i++) {
        int a_start = td->A_row_ptr[i];
        int a_end = td->A_row_ptr[i + 1];
        
        for (int p = a_start; p < a_end; p++) {
            int k = td->A_csr[p].c;
            double val_A = td->A_csr[p].val;
            
            int b_start = td->B_row_ptr[k];
            int b_end = td->B_row_ptr[k + 1];
            
            for (int q = b_start; q < b_end; q++) {
                int j = td->B_csr[q].c;
                accumulator[j] += val_A * td->B_csr[q].val;
            }
        }
        
        for (int j = 0; j < td->ncols; j++) {
            if (accumulator[j] != 0.0) {
                if (td->local_nnz >= td->local_cap) {
                    td->local_cap *= 2;
                    td->local_C = realloc(td->local_C, td->local_cap * sizeof(COOElement));
                }
                td->local_C[td->local_nnz].r = i;
                td->local_C[td->local_nnz].c = j;
                td->local_C[td->local_nnz].val = accumulator[j];
                td->local_nnz++;
                accumulator[j] = 0.0;
            }
        }
    }
    
    free(accumulator);
    return NULL;
}

/* Multi-threaded SpMM parallel architecture */
TSparseMatrix *spmm_parallel(TSparseMatrix *A, TSparseMatrix *B, int num_threads) {
    if (A == NULL || B == NULL || A->ncols != B->nrows || num_threads <= 0) return NULL;

    int *A_row_ptr;
    COOElement *A_csr;
    build_pseudo_csr(A, &A_row_ptr, &A_csr);

    int *B_row_ptr;
    COOElement *B_csr;
    build_pseudo_csr(B, &B_row_ptr, &B_csr);

    pthread_t *threads = malloc(num_threads * sizeof(pthread_t));
    ThreadData *t_data = malloc(num_threads * sizeof(ThreadData));

    int rows_per_thread = A->nrows / num_threads;
    int remainder = A->nrows % num_threads;
    int current_row = 0;

    for (int i = 0; i < num_threads; i++) {
        t_data[i].start_row = current_row;
        int rows_for_this_thread = rows_per_thread + (i < remainder ? 1 : 0);
        current_row += rows_for_this_thread;
        t_data[i].end_row = current_row;

        t_data[i].ncols = B->ncols;
        t_data[i].A_row_ptr = A_row_ptr;
        t_data[i].A_csr = A_csr;
        t_data[i].B_row_ptr = B_row_ptr;
        t_data[i].B_csr = B_csr;

        pthread_create(&threads[i], NULL, spmm_worker, &t_data[i]);
    }

    int total_nnz = 0;
    for (int i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
        total_nnz += t_data[i].local_nnz;
    }

    TSparseMatrix *C = malloc(sizeof(TSparseMatrix));
    C->nrows = A->nrows;
    C->ncols = B->ncols;
    C->nnz = total_nnz;
    C->elements = malloc(total_nnz * sizeof(COOElement));

    int offset = 0;
    for (int i = 0; i < num_threads; i++) {
        for (int j = 0; j < t_data[i].local_nnz; j++) {
            C->elements[offset++] = t_data[i].local_C[j];
        }
        free(t_data[i].local_C);
    }

    free(A_row_ptr); 
    free(A_csr);
    free(B_row_ptr); 
    free(B_csr);
    free(threads); 
    free(t_data);

    return C;
}