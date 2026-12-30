CC      ?= clang
UNAME_M := $(shell uname -m)
ARCH    ?= $(if $(filter armv7% armv8l,$(UNAME_M)),-mfpu=neon,)

CFLAGS  := -std=c11 -O3 -Wall -Wextra -D_POSIX_C_SOURCE=200809L -pthread -Iinclude -Isrc/c
LDFLAGS := -lm -pthread
SRC_C   := $(wildcard src/c/*.c)
LIB_SO  := src/samytensor/libsamytensor.so

.PHONY: all lib test test-c test-py bench clean

all: lib test

lib: $(LIB_SO)

$(LIB_SO): $(SRC_C) include/samytensor.h
	$(CC) $(CFLAGS) $(ARCH) -fPIC -shared $(SRC_C) -o $(LIB_SO) $(LDFLAGS)

test-c:
	$(CC) $(CFLAGS) $(ARCH) $(SRC_C) tests/test_ops.c -o tests/test_ops $(LDFLAGS)
	./tests/test_ops

test-py: $(LIB_SO)
	PYTHONPATH=src python3 tests/test_basico.py
	PYTHONPATH=src python3 tests/test_nuevo.py
	PYTHONPATH=src python3 tests/test_buffers.py
	PYTHONPATH=src python3 tests/test_transformer.py

test: test-c test-py

bench: $(LIB_SO)
	PYTHONPATH=src python3 bench/bench.py

clean:
	rm -f $(LIB_SO) tests/test_ops
