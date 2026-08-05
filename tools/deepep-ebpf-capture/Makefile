CUDA_HOME ?= /usr/local/cuda
CXX ?= g++
BUILD_DIR ?= build

CXXFLAGS := -O2 -g -std=c++17 -fPIC -Wall -Wextra -Werror \
	-I$(CUDA_HOME)/include -Iinclude
LDFLAGS := -shared -Wl,-z,defs -Wl,-z,now -ldl -pthread

.PHONY: all clean

all: $(BUILD_DIR)/libdeepep_cuda_audit.so

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/libdeepep_cuda_audit.so: src/cuda_interposer.cpp include/deepep_capture_abi.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f $(BUILD_DIR)/libdeepep_cuda_audit.so
