# SPDX-License-Identifier: Apache-2.0
# A small CUDA project as people write them: `make NVCC=nvcc ARCH=-arch=sm_121a`, or NVCC="python3 .../tools/emu_nvcc.py"
NVCC ?= nvcc
ARCH ?= --generate-code arch=compute_121a,code=[sm_121a,compute_121a]
OUT ?= .
SRC := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
FLAGS := -m64 -std=c++17 -O2 --threads 0 -fmad=false -I$(SRC)inc -DTIMES=3 '-DNAMES="one,two"' -Xcompiler -Wall,-Wno-unused -Xptxas -O3 $(ARCH)

all: $(OUT)/program
$(OUT)/libparts.a: $(OUT)/histogram.o $(OUT)/numbers.o
	ar rcs $@ $^
$(OUT)/program: $(OUT)/main.o $(OUT)/kernels.o $(OUT)/libparts.a
	$(NVCC) $(ARCH) -o $@ $(OUT)/main.o $(OUT)/kernels.o -L$(OUT) -lparts
$(OUT)/%.o: $(SRC)%.cu
	$(NVCC) $(FLAGS) -MMD -MP -c $< -o $@
$(OUT)/%.o: $(SRC)%.cpp
	$(NVCC) $(FLAGS) --compile --output-file=$@ $<
