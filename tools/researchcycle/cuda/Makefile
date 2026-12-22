CXX ?= c++
NVCC ?= nvcc
ARCH ?= sm_120
HEADERS = problem.h planning.h evidence.h risk.h simulation.h aggregation.h
OUT ?= .

$(OUT)/cycles-cuda: engine.cpp $(HEADERS)
	$(NVCC) -x cu -std=c++17 -O3 --fmad=false -arch=$(ARCH) $(NVCCFLAGS) $< -o $@

$(OUT)/cycles-cpu: engine.cpp $(HEADERS)
	$(CXX) -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror $< -o $@

$(OUT)/cycles-test: test_native.cpp $(HEADERS)
	$(CXX) -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror $< -o $@

.PHONY: cuda cpu test-native
cuda: $(OUT)/cycles-cuda
cpu: $(OUT)/cycles-cpu
test-native: $(OUT)/cycles-test
	$(OUT)/cycles-test
