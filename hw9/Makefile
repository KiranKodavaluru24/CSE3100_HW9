# Makefile for High-Performance Parallel SpMM / CSR5
TARGET_SEQ  = test-spmm-seq
TARGET_PAR  = test-spmm-par
TARGET_TEST = run-verification

SRCS_CORE   = mmio.c mmul_sparse.c csr5.c
OBJS_CORE   = mmio.o mmul_sparse.o csr5.o

CC          = gcc
CFLAGS      = -Wall -Wextra -pthread -O2 -g -std=c99

all: $(TARGET_SEQ) $(TARGET_PAR) $(TARGET_TEST)

$(TARGET_SEQ): main_seq.o $(OBJS_CORE)
	$(CC) $(CFLAGS) -o $@ $^

$(TARGET_PAR): main_par.o $(OBJS_CORE)
	$(CC) $(CFLAGS) -o $@ $^

$(TARGET_TEST): verify_tester.o $(OBJS_CORE)
	$(CC) $(CFLAGS) -o $@ $^

%.o: %.c matrix.h mmio.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f *.o $(TARGET_SEQ) $(TARGET_PAR) $(TARGET_TEST)

.PHONY: all clean