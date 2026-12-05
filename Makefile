CC = gcc
TYPE ?= double
CFLAGS = -std=c11 -Wall -Wextra -Wpedantic -fopenmp -DFAST_MAT_TYPE=$(TYPE)

.PHONY: all lib test bench clean

all: lib test bench

lib: fastmat.c fastmat.h
	$(CC) $(CFLAGS) -O3 -march=native -DNDEBUG -c fastmat.c -o fastmat.o
	$(AR) rcs libfastmat.a fastmat.o

test: test.c fastmat.c fastmat.h
	$(CC) $(CFLAGS) -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer test.c fastmat.c -o test -lm
	./test

bench: bench.c fastmat.c fastmat.h
	$(CC) $(CFLAGS) -O3 -march=native -DNDEBUG -DFASTMAT_BENCH bench.c fastmat.c -o bench -lm
	./bench

clean:
	rm -f test bench fastmat.o libfastmat.a

