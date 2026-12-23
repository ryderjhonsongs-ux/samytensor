CC      ?= clang
UNAME_M := $(shell uname -m)

ifeq ($(filter armv7%,$(UNAME_M)),$(UNAME_M))
  ARCH  ?= -mcpu=native -mfpu=neon-vfpv4
else ifeq ($(filter arm%,$(UNAME_M)),$(UNAME_M))
  ARCH  ?= -mcpu=native -mfpu=neon
else
  ARCH  ?=
endif

CFLAGS  := -std=c11 -O3 -Wall -Wextra -Wpedantic -D_POSIX_C_SOURCE=200809L -Iinclude
LDFLAGS := -lm

SRC_C   := src/c/arena.c src/c/tensor.c src/c/ops_scalar.c src/c/ops_neon.c src/c/autograd.c
LIB_SO  := src/samytensor/libsamytensor.so

.PHONY: all lib test test-c test-py xor bench clean

all: lib test-c xor bench

lib: $(LIB_SO)

$(LIB_SO): $(SRC_C) include/samytensor.h
	$(CC) $(CFLAGS) $(ARCH) -fPIC -shared $(SRC_C) -o $(LIB_SO) $(LDFLAGS)

test-c: $(SRC_C) tests/test_ops.c include/samytensor.h
	$(CC) $(CFLAGS) $(ARCH) $(SRC_C) tests/test_ops.c -o tests/test_ops $(LDFLAGS)
	./tests/test_ops

test-py: $(LIB_SO)
	PYTHONPATH=src python3 tests/test_basico.py

test: test-c test-py

xor: $(SRC_C) examples/xor.c include/samytensor.h
	$(CC) $(CFLAGS) $(ARCH) $(SRC_C) examples/xor.c -o examples/xor $(LDFLAGS)
	./examples/xor

bench: $(SRC_C) bench/bench_matmul.c include/samytensor.h
	$(CC) $(CFLAGS) $(ARCH) $(SRC_C) bench/bench_matmul.c -o bench/bench_matmul $(LDFLAGS)
	./bench/bench_matmul

clean:
	rm -f $(LIB_SO) tests/test_ops examples/xor bench/bench_matmul
