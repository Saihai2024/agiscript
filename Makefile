CXX := g++
CXXFLAGS := -std=c++23 -O3 -march=native -fopenmp -Wall -Wextra
PY_INCLUDES := $(shell python3-config --includes)
PY_LDFLAGS := $(shell python3-config --ldflags --embed)
EXT_SUFFIX := $(shell python3-config --extension-suffix)
ROOT_DIR := $(shell pwd)

NATIVE_SO := agiscript/_agi_native$(EXT_SUFFIX)
BRAIN1_SO := agiscript/_brain1_core.so
BIN_AGI := bin/agi
BIN_PY40 := bin/python4.0
BIN_PY4 := bin/python4

.PHONY: all clean test bench install

all: $(NATIVE_SO) $(BRAIN1_SO) $(BIN_AGI) $(BIN_PY40) $(BIN_PY4)

$(NATIVE_SO): src/core/_agi_native.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $(PY_INCLUDES) $< -o $@.tmp -lssl -lcrypto -fopenmp
	mv -f $@.tmp $@

# Brain 1.0 fused inference kernel: plain C ABI, loaded with ctypes (no Python headers)
$(BRAIN1_SO): src/kernels/brain1_core.cpp
	$(CXX) $(CXXFLAGS) -ffp-contract=off -shared -fPIC $< -o $@.tmp -fopenmp
	mv -f $@.tmp $@

$(BIN_AGI): src/core/agi_main.cpp $(NATIVE_SO)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -DAGI_ROOT_DIR=\"$(ROOT_DIR)\" $(PY_INCLUDES) $< -o $@.tmp $(PY_LDFLAGS) -fopenmp
	mv -f $@.tmp $@
	ln -sf agi bin/python4
	ln -sf agi bin/python4.0

# legacy names: the banner switches on argv[0], so these must stay links to bin/agi
$(BIN_PY40): $(BIN_AGI)
	ln -sf agi $(BIN_PY40)

$(BIN_PY4): $(BIN_AGI)
	ln -sf agi $(BIN_PY4)

install: all
	ln -sf $(ROOT_DIR)/$(BIN_AGI) /usr/local/bin/agi
	ln -sf $(ROOT_DIR)/$(BIN_PY40) /usr/local/bin/python4.0
	ln -sf $(ROOT_DIR)/$(BIN_PY4) /usr/local/bin/python4

test: all
	env -u PYTHON4_ECOSYSTEM -u AGI_ECOSYSTEM ./$(BIN_AGI) tests/test_agiscript_suite.py

bench: all
	./$(BIN_AGI) benchmarks/bench_vs_cpp.py

clean:
	rm -f agiscript/_agi_native*.so $(BRAIN1_SO) $(BIN_AGI) $(BIN_PY40) $(BIN_PY4)
