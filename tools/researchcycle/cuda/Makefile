CXX ?= c++
NVCC ?= nvcc
ARCH ?= sm_120
HEADERS = problem.h planning.h evidence.h risk.h simulation.h
OUT ?= .

$(OUT)/cycles-cuda: engine.cpp $(HEADERS)
	$(NVCC) -x cu -std=c++17 -O3 --fmad=false -arch=$(ARCH) $(NVCCFLAGS) $< -o $@

$(OUT)/cycles-cpu: engine.cpp $(HEADERS)
	$(CXX) -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror $< -o $@

.PHONY: cuda cpu
cuda: $(OUT)/cycles-cuda
cpu: $(OUT)/cycles-cpu
