#pragma once

#include <stdint.h>

#define DEEPEP_CAPTURE_ABI_VERSION 1U
#define DEEPEP_CAPTURE_SHM_MAGIC 0x44504550U /* "DPEP" */
#define DEEPEP_CAPTURE_SYMBOL_LEN 96U
#define DEEPEP_CAPTURE_DEFAULT_CAPACITY 65536U

enum deepep_capture_op : uint32_t {
    DEEPEP_CAPTURE_OP_UNKNOWN = 0,
    DEEPEP_CAPTURE_OP_DISPATCH = 1,
    DEEPEP_CAPTURE_OP_COMBINE = 2,
};

enum deepep_capture_record_type : uint32_t {
    DEEPEP_CAPTURE_CPU_ENTER = 1,
    DEEPEP_CAPTURE_CPU_EXIT = 2,
    DEEPEP_CAPTURE_GPU_SPAN = 3,
    DEEPEP_CAPTURE_GPU_DROPPED = 4,
};

/* This value is stored in the pinned BPF active_calls map. */
struct deepep_capture_active_call {
    uint64_t call_id;
    uint64_t cpu_enter_ns;
    uint32_t symbol_id;
    uint32_t op;
    uint32_t depth;
    uint32_t reserved;
};

/* Fixed-size records make the mmap ring readable without a schema library. */
struct deepep_capture_record {
    uint64_t sequence;
    uint64_t call_id;
    uint64_t cpu_timestamp_ns;
    uint64_t cpu_end_ns;
    uint64_t stream;
    double gpu_duration_us;
    uint32_t type;
    uint32_t op;
    uint32_t pid;
    uint32_t tid;
    uint32_t symbol_id;
    int32_t device;
    uint32_t depth;
    uint32_t flags;
    char symbol[DEEPEP_CAPTURE_SYMBOL_LEN];
};

struct deepep_capture_shm_header {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t record_size;
    uint32_t capacity;
    uint64_t write_sequence;
    uint64_t overwritten_records;
    uint8_t reserved[32];
};
