CXX := g++
CXXFLAGS := -std=c++23 -O3 -march=native -fopenmp -Wall -Wextra
PY_INCLUDES := $(shell python3-config --includes)
PY_LDFLAGS := $(shell python3-config --ldflags --embed)
EXT_SUFFIX := $(shell python3-config --extension-suffix)
ROOT_DIR := $(shell pwd)

NATIVE_SO := agiscript/_agi_native$(EXT_SUFFIX)
BRAIN1_SO := agiscript/_brain1_core.so
QGRAPH_SO := agiscript/_qgraph_core.so
BTRAIN_SO := agiscript/_brain_train_core.so
AGIVM_SO := agiscript/_agi_vm.so
TENSOR_SO := agiscript/_agi_tensor.so
TORCH_SO := agiscript/_agi_torch.so
BIN_AGI := bin/agi
BIN_AGI_RUN := bin/agi-run
BIN_PY40 := bin/python4.0
BIN_PY4 := bin/python4
BIN_PY5 := bin/python5

.PHONY: all clean test bench install

all: $(NATIVE_SO) $(BRAIN1_SO) $(QGRAPH_SO) $(BTRAIN_SO) $(AGIVM_SO) $(TENSOR_SO) $(TORCH_SO) $(BIN_AGI_RUN) $(BIN_AGI) $(BIN_PY40) $(BIN_PY4) $(BIN_PY5)

$(NATIVE_SO): src/core/_agi_native.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $(PY_INCLUDES) $< -o $@.tmp -lssl -lcrypto -fopenmp
	mv -f $@.tmp $@

# Brain 1.0 fused inference kernel: plain C ABI, loaded with ctypes (no Python headers)
$(BRAIN1_SO): src/kernels/brain1_core.cpp
	$(CXX) $(CXXFLAGS) -ffp-contract=off -shared -fPIC $< -o $@.tmp -fopenmp
	mv -f $@.tmp $@

# Graph Quantum native C++23 / OpenMP kernel
$(QGRAPH_SO): src/kernels/qgraph_core.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $< -o $@.tmp -fopenmp
	mv -f $@.tmp $@

# Brain fused training & feature-packing native C++23 / OpenMP kernel
$(BTRAIN_SO): src/kernels/brain_train_core.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $< -o $@.tmp -fopenmp
	mv -f $@.tmp $@

# Self-developed Binary Register VM + In-Process x86_64 Machine-Code Compiler + No-GIL Pool
$(AGIVM_SO): src/kernels/agi_vm.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $< -o $@.tmp -lpthread
	mv -f $@.tmp $@

# NumAGI Native C++23 SIMD+OpenMP Tensor Engine (zero libpython)
$(TENSOR_SO): src/kernels/agi_tensor.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $< -o $@.tmp -fopenmp
	mv -f $@.tmp $@

# AGI-Torch Native C++23 AVX-512+OpenMP AI Training Engine (zero libpython)
$(TORCH_SO): src/kernels/agi_torch.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC $< -o $@.tmp -fopenmp
	mv -f $@.tmp $@

# Standalone pure-native machine-code runner (zero libpython, zero OpenSSL)
$(BIN_AGI_RUN): src/core/agi_run.cpp src/kernels/agi_vm.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $< -o $@.tmp -lpthread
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

$(BIN_PY5): $(BIN_AGI)
	ln -sf agi $(BIN_PY5)

install: all
	ln -sf $(ROOT_DIR)/$(BIN_AGI) /usr/local/bin/agi
	ln -sf $(ROOT_DIR)/$(BIN_AGI_RUN) /usr/local/bin/agi-run
	ln -sf $(ROOT_DIR)/$(BIN_PY40) /usr/local/bin/python4.0
	ln -sf $(ROOT_DIR)/$(BIN_PY4) /usr/local/bin/python4
	ln -sf $(ROOT_DIR)/$(BIN_PY5) /usr/local/bin/python5

test: all
	env -u PYTHON4_ECOSYSTEM -u AGI_ECOSYSTEM ./$(BIN_AGI) tests/test_agiscript_suite.py
	env -u PYTHON4_ECOSYSTEM -u AGI_ECOSYSTEM ./$(BIN_AGI) tests/test_quantum.py
	env -u PYTHON4_ECOSYSTEM -u AGI_ECOSYSTEM ./$(BIN_AGI) tests/test_agi_vm.py
	env -u PYTHON4_ECOSYSTEM -u AGI_ECOSYSTEM ./$(BIN_AGI) tests/test_native_aot.py
	env -u PYTHON4_ECOSYSTEM -u AGI_ECOSYSTEM ./$(BIN_AGI) tests/test_numagi_and_containers.py
	env -u PYTHON4_ECOSYSTEM -u AGI_ECOSYSTEM ./$(BIN_AGI) tests/test_agitorch.py
	env -u PYTHON4_ECOSYSTEM -u AGI_ECOSYSTEM ./$(BIN_AGI) tests/test_agillm.py

bench: all
	./$(BIN_AGI) benchmarks/bench_vs_cpp.py
	./$(BIN_AGI) benchmarks/bench_quantum.py

clean:
	rm -f $(BIN_PY5)
	rm -f agiscript/_agi_native*.so $(BRAIN1_SO) $(QGRAPH_SO) $(BTRAIN_SO) $(AGIVM_SO) $(TENSOR_SO) $(TORCH_SO) $(BIN_AGI_RUN) $(BIN_AGI) $(BIN_PY40) $(BIN_PY4)
