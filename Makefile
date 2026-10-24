CXX := g++
CXXFLAGS := -std=c++23 -O3 -march=native -fopenmp -Wall -Wextra
PY_INCLUDES := $(shell python3-config --includes)
PY_LDFLAGS := $(shell python3-config --ldflags --embed)
EXT_SUFFIX := $(shell python3-config --extension-suffix)
ROOT_DIR := $(shell pwd)

NATIVE_SO := py4/_py4_native$(EXT_SUFFIX)
BIN_PY40 := bin/python4.0
BIN_PY4 := bin/python4

.PHONY: all clean test bench install

all: $(NATIVE_SO) $(BIN_PY40) $(BIN_PY4)

$(NATIVE_SO): src/core/_py4_native.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $(PY_INCLUDES) $< -o $@ -lssl -lcrypto -fopenmp

$(BIN_PY40): src/core/python4_main.cpp $(NATIVE_SO)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -DPY4_ROOT_DIR=\"$(ROOT_DIR)\" $(PY_INCLUDES) $< -o $@ $(PY_LDFLAGS) -fopenmp

$(BIN_PY4): $(BIN_PY40)
	ln -sf python4.0 $(BIN_PY4)

install: all
	ln -sf $(ROOT_DIR)/$(BIN_PY40) /usr/local/bin/python4.0
	ln -sf $(ROOT_DIR)/$(BIN_PY40) /usr/local/bin/python4

test: all
	./$(BIN_PY40) tests/test_python4_suite.py

bench: all
	./$(BIN_PY40) benchmarks/bench_vs_cpp.py

clean:
	rm -f py4/_py4_native*.so $(BIN_PY40) $(BIN_PY4)
