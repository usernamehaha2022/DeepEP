#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <linux/bpf.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "deepep_capture_abi.h"

namespace {

constexpr size_t kMaxOutstandingSpans = 8192;
constexpr auto kPollInterval = std::chrono::microseconds(200);
static_assert(sizeof(deepep_capture_shm_header) == 64, "shared-memory header ABI changed");
static_assert(sizeof(deepep_capture_record) == 176, "shared-memory record ABI changed");

uint64_t monotonic_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

int bpf_obj_get(const char* path) {
    union bpf_attr attr{};
    attr.pathname = reinterpret_cast<uint64_t>(path);
    return static_cast<int>(syscall(__NR_bpf, BPF_OBJ_GET, &attr, sizeof(attr)));
}

template <typename Key, typename Value>
bool bpf_lookup(int map_fd, const Key& key, Value* value) {
    if (map_fd < 0)
        return false;
    union bpf_attr attr{};
    attr.map_fd = static_cast<uint32_t>(map_fd);
    attr.key = reinterpret_cast<uint64_t>(&key);
    attr.value = reinterpret_cast<uint64_t>(value);
    return syscall(__NR_bpf, BPF_MAP_LOOKUP_ELEM, &attr, sizeof(attr)) == 0;
}

void* cuda_driver_handle() {
    static void* handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    return handle;
}

template <typename Fn>
Fn load_driver(const char* name) {
    void* handle = cuda_driver_handle();
    return reinterpret_cast<Fn>(handle ? dlsym(handle, name) : nullptr);
}

struct DriverApi {
    using EventCreate = CUresult (*)(CUevent*, unsigned int);
    using EventRecord = CUresult (*)(CUevent, CUstream);
    using EventQuery = CUresult (*)(CUevent);
    using EventElapsed = CUresult (*)(float*, CUevent, CUevent);
    using EventDestroy = CUresult (*)(CUevent);
    using CtxGetCurrent = CUresult (*)(CUcontext*);
    using CtxGetDevice = CUresult (*)(CUdevice*);
    using CtxPushCurrent = CUresult (*)(CUcontext);
    using CtxPopCurrent = CUresult (*)(CUcontext*);

    EventCreate event_create = load_driver<EventCreate>("cuEventCreate");
    EventRecord event_record = load_driver<EventRecord>("cuEventRecord");
    EventQuery event_query = load_driver<EventQuery>("cuEventQuery");
    EventElapsed event_elapsed = load_driver<EventElapsed>("cuEventElapsedTime");
    EventDestroy event_destroy = load_driver<EventDestroy>("cuEventDestroy_v2");
    CtxGetCurrent ctx_get_current = load_driver<CtxGetCurrent>("cuCtxGetCurrent");
    CtxGetDevice ctx_get_device = load_driver<CtxGetDevice>("cuCtxGetDevice");
    CtxPushCurrent ctx_push_current = load_driver<CtxPushCurrent>("cuCtxPushCurrent_v2");
    CtxPopCurrent ctx_pop_current = load_driver<CtxPopCurrent>("cuCtxPopCurrent_v2");

    bool ready() const {
        return event_create && event_record && event_query && event_elapsed && event_destroy && ctx_get_current && ctx_get_device &&
            ctx_push_current && ctx_pop_current;
    }
};

struct StreamSpan {
    CUstream stream = nullptr;
    CUcontext context = nullptr;
    CUevent start = nullptr;
    CUevent end = nullptr;
    uint64_t cpu_start_ns = 0;
    uint64_t cpu_end_ns = 0;
    int device = -1;
    uint32_t launches = 0;
};

struct Invocation {
    deepep_capture_active_call call{};
    uint64_t pid_tgid = 0;
    std::unordered_map<uintptr_t, StreamSpan> spans;
    bool dropped = false;
};

struct InvocationKey {
    uint64_t pid_tgid;
    uint64_t call_id;

    bool operator==(const InvocationKey& other) const { return pid_tgid == other.pid_tgid && call_id == other.call_id; }
};

struct InvocationKeyHash {
    size_t operator()(const InvocationKey& key) const {
        return std::hash<uint64_t>{}(key.pid_tgid ^ (key.call_id * 0x9e3779b97f4a7c15ULL));
    }
};

struct LaunchToken {
    InvocationKey key{};
    bool captured = false;
};

class Output {
public:
    Output() {
        const char* output_path = getenv("DEEPEP_CAPTURE_OUTPUT");
        if (output_path)
            output_fd_ = open(output_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0640);

        const char* session = getenv("DEEPEP_CAPTURE_SESSION");
        if (!session)
            return;
        const char* ring_dir = getenv("DEEPEP_CAPTURE_SHM_DIR");
        if (!ring_dir)
            ring_dir = "/dev/shm";
        char path[256];
        snprintf(path, sizeof(path), "%s/deepep-capture-%s-%d.ring", ring_dir, session, getpid());
        ring_fd_ = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0660);
        if (ring_fd_ < 0)
            return;
        ring_size_ = sizeof(deepep_capture_shm_header) + DEEPEP_CAPTURE_DEFAULT_CAPACITY * sizeof(deepep_capture_record);
        if (ftruncate(ring_fd_, static_cast<off_t>(ring_size_)) != 0)
            return;
        ring_ = mmap(nullptr, ring_size_, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd_, 0);
        if (ring_ == MAP_FAILED) {
            ring_ = nullptr;
            return;
        }
        flock(ring_fd_, LOCK_EX);
        auto* header = static_cast<deepep_capture_shm_header*>(ring_);
        if (header->magic != DEEPEP_CAPTURE_SHM_MAGIC || header->abi_version != DEEPEP_CAPTURE_ABI_VERSION ||
            header->record_size != sizeof(deepep_capture_record) || header->capacity != DEEPEP_CAPTURE_DEFAULT_CAPACITY) {
            memset(ring_, 0, ring_size_);
            header->magic = DEEPEP_CAPTURE_SHM_MAGIC;
            header->abi_version = DEEPEP_CAPTURE_ABI_VERSION;
            header->record_size = sizeof(deepep_capture_record);
            header->capacity = DEEPEP_CAPTURE_DEFAULT_CAPACITY;
        }
        flock(ring_fd_, LOCK_UN);
    }

    ~Output() {
        if (ring_)
            munmap(ring_, ring_size_);
        if (ring_fd_ >= 0)
            close(ring_fd_);
        if (output_fd_ >= 0)
            close(output_fd_);
    }

    void gpu_span(const Invocation& invocation, const StreamSpan& span, double duration_us) {
        deepep_capture_record record{};
        fill_common(&record, invocation);
        record.type = DEEPEP_CAPTURE_GPU_SPAN;
        record.cpu_timestamp_ns = span.cpu_start_ns;
        record.cpu_end_ns = span.cpu_end_ns;
        record.stream = reinterpret_cast<uintptr_t>(span.stream);
        record.gpu_duration_us = duration_us;
        record.device = span.device;
        record.flags = span.launches;
        write_ring(record);

        const char* op = invocation.call.op == DEEPEP_CAPTURE_OP_DISPATCH ? "dispatch" : "combine";
        char line[768];
        const int length = snprintf(line,
                                    sizeof(line),
                                    "{\"type\":\"gpu_span\",\"call_id\":%" PRIu64
                                    ",\"pid\":%u,\"tid\":%u,\"op\":\"%s\",\"symbol_id\":%u"
                                    ",\"depth\":%u,\"device\":%d,\"stream\":%" PRIu64 ",\"launches\":%u,\"cpu_timestamp_ns\":%" PRIu64
                                    ",\"cpu_end_ns\":%" PRIu64 ",\"gpu_duration_us\":%.3f}\n",
                                    invocation.call.call_id,
                                    static_cast<uint32_t>(invocation.pid_tgid >> 32),
                                    static_cast<uint32_t>(invocation.pid_tgid),
                                    op,
                                    invocation.call.symbol_id,
                                    invocation.call.depth,
                                    span.device,
                                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(span.stream)),
                                    span.launches,
                                    span.cpu_start_ns,
                                    span.cpu_end_ns,
                                    duration_us);
        write_json(line, length < static_cast<int>(sizeof(line)) ? length : static_cast<int>(sizeof(line) - 1));
    }

    void dropped(const Invocation& invocation) {
        deepep_capture_record record{};
        fill_common(&record, invocation);
        record.type = DEEPEP_CAPTURE_GPU_DROPPED;
        record.cpu_timestamp_ns = monotonic_ns();
        record.device = -1;
        write_ring(record);
        char line[384];
        const int length = snprintf(line,
                                    sizeof(line),
                                    "{\"type\":\"gpu_dropped\",\"call_id\":%" PRIu64 ",\"pid\":%u,\"tid\":%u,\"symbol_id\":%u}\n",
                                    invocation.call.call_id,
                                    static_cast<uint32_t>(invocation.pid_tgid >> 32),
                                    static_cast<uint32_t>(invocation.pid_tgid),
                                    invocation.call.symbol_id);
        write_json(line, length < static_cast<int>(sizeof(line)) ? length : static_cast<int>(sizeof(line) - 1));
    }

private:
    static void fill_common(deepep_capture_record* record, const Invocation& invocation) {
        record->call_id = invocation.call.call_id;
        record->op = invocation.call.op;
        record->pid = static_cast<uint32_t>(invocation.pid_tgid >> 32);
        record->tid = static_cast<uint32_t>(invocation.pid_tgid);
        record->symbol_id = invocation.call.symbol_id;
        record->depth = invocation.call.depth;
    }

    void write_json(const char* line, int length) {
        if (output_fd_ >= 0 && length > 0)
            (void)write(output_fd_, line, static_cast<size_t>(length));
    }

    void write_ring(deepep_capture_record record) {
        if (!ring_ || ring_fd_ < 0)
            return;
        flock(ring_fd_, LOCK_EX);
        auto* header = static_cast<deepep_capture_shm_header*>(ring_);
        const uint64_t sequence = header->write_sequence;
        record.sequence = sequence;
        auto* records = reinterpret_cast<deepep_capture_record*>(header + 1);
        records[sequence % header->capacity] = record;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        header->write_sequence = sequence + 1;
        if (sequence >= header->capacity)
            ++header->overwritten_records;
        flock(ring_fd_, LOCK_UN);
    }

    int output_fd_ = -1;
    int ring_fd_ = -1;
    void* ring_ = nullptr;
    size_t ring_size_ = 0;
};

class Recorder {
public:
    Recorder() {
        const char* active_path = getenv("DEEPEP_CAPTURE_ACTIVE_MAP");
        const char* live_path = getenv("DEEPEP_CAPTURE_LIVE_MAP");
        if (active_path)
            active_map_fd_ = bpf_obj_get(active_path);
        if (live_path)
            live_map_fd_ = bpf_obj_get(live_path);
    }

    ~Recorder() { shutdown(); }

    bool enabled() const { return active_map_fd_ >= 0 && live_map_fd_ >= 0 && api_.ready(); }

    LaunchToken before_launch(CUstream stream) {
        const uint64_t pid_tgid = (static_cast<uint64_t>(getpid()) << 32) | static_cast<uint32_t>(syscall(SYS_gettid));
        deepep_capture_active_call active{};
        if (!bpf_lookup(active_map_fd_, pid_tgid, &active))
            return {};
        ensure_worker();

        std::lock_guard<std::mutex> lock(mu_);
        InvocationKey key{pid_tgid, active.call_id};
        LaunchToken token{key, true};
        auto& invocation = invocations_[key];
        if (!invocation) {
            invocation = std::make_shared<Invocation>();
            invocation->call = active;
            invocation->pid_tgid = pid_tgid;
        }
        const uintptr_t stream_key = reinterpret_cast<uintptr_t>(stream);
        auto found = invocation->spans.find(stream_key);
        if (found != invocation->spans.end())
            return token;
        if (outstanding_spans_ >= kMaxOutstandingSpans) {
            invocation->dropped = true;
            return token;
        }

        StreamSpan span{};
        span.stream = stream;
        if (api_.ctx_get_current(&span.context) != CUDA_SUCCESS || !span.context || api_.ctx_get_device(&span.device) != CUDA_SUCCESS ||
            !acquire_events(&span)) {
            invocation->dropped = true;
            return token;
        }
        span.cpu_start_ns = monotonic_ns();
        if (api_.event_record(span.start, stream) != CUDA_SUCCESS) {
            release_events(span, false);
            invocation->dropped = true;
            return token;
        }
        invocation->spans.emplace(stream_key, span);
        ++outstanding_spans_;
        return token;
    }

    void after_launch(CUstream stream, const LaunchToken& token) {
        if (!token.captured)
            return;
        std::lock_guard<std::mutex> lock(mu_);
        auto invocation_it = invocations_.find(token.key);
        if (invocation_it == invocations_.end())
            return;
        auto span_it = invocation_it->second->spans.find(reinterpret_cast<uintptr_t>(stream));
        if (span_it == invocation_it->second->spans.end())
            return;
        StreamSpan& span = span_it->second;
        span.cpu_end_ns = monotonic_ns();
        ++span.launches;
        if (api_.event_record(span.end, stream) != CUDA_SUCCESS)
            invocation_it->second->dropped = true;
    }

    void shutdown() {
        if (!worker_started_.load(std::memory_order_acquire))
            return;
        stop_.store(true, std::memory_order_release);
        if (worker_.joinable())
            worker_.join();
        if (active_map_fd_ >= 0)
            close(active_map_fd_);
        if (live_map_fd_ >= 0)
            close(live_map_fd_);
        active_map_fd_ = live_map_fd_ = -1;
    }

private:
    void ensure_worker() {
        bool expected = false;
        if (worker_started_.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
            worker_ = std::thread([this] { worker_loop(); });
    }

    bool acquire_events(StreamSpan* span) {
        auto& pool = event_pool_[span->context];
        if (!pool.empty()) {
            span->start = pool.back().first;
            span->end = pool.back().second;
            pool.pop_back();
            return true;
        }
        if (api_.event_create(&span->start, CU_EVENT_DEFAULT) != CUDA_SUCCESS)
            return false;
        if (api_.event_create(&span->end, CU_EVENT_DEFAULT) != CUDA_SUCCESS) {
            api_.event_destroy(span->start);
            span->start = nullptr;
            return false;
        }
        return true;
    }

    void release_events(const StreamSpan& span, bool reusable) {
        if (reusable && span.start && span.end) {
            event_pool_[span.context].emplace_back(span.start, span.end);
            return;
        }
        if (span.start)
            api_.event_destroy(span.start);
        if (span.end)
            api_.event_destroy(span.end);
    }

    void worker_loop() {
        while (!stop_.load(std::memory_order_acquire)) {
            collect_finished_calls();
            poll_pending();
            std::this_thread::sleep_for(kPollInterval);
        }
        collect_finished_calls();
        for (int i = 0; i < 10 && !pending_.empty(); ++i) {
            poll_pending();
            std::this_thread::sleep_for(kPollInterval);
        }
        for (const auto& invocation : pending_)
            output_.dropped(*invocation);
    }

    void collect_finished_calls() {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto it = invocations_.begin(); it != invocations_.end();) {
            deepep_capture_active_call unused{};
            const uint64_t call_id = it->first.call_id;
            if (!bpf_lookup(live_map_fd_, call_id, &unused)) {
                pending_.push_back(it->second);
                it = invocations_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void poll_pending() {
        for (auto invocation_it = pending_.begin(); invocation_it != pending_.end();) {
            bool ready = !(*invocation_it)->dropped;
            for (const auto& item : (*invocation_it)->spans) {
                const StreamSpan& span = item.second;
                CUcontext popped = nullptr;
                if (api_.ctx_push_current(span.context) != CUDA_SUCCESS) {
                    ready = false;
                    break;
                }
                const CUresult result = api_.event_query(span.end);
                api_.ctx_pop_current(&popped);
                if (result == CUDA_ERROR_NOT_READY) {
                    ready = false;
                    break;
                }
                if (result != CUDA_SUCCESS) {
                    (*invocation_it)->dropped = true;
                    ready = false;
                    break;
                }
            }
            if (!ready) {
                if ((*invocation_it)->dropped) {
                    output_.dropped(**invocation_it);
                    destroy_invocation(**invocation_it);
                    invocation_it = pending_.erase(invocation_it);
                } else {
                    ++invocation_it;
                }
                continue;
            }
            for (const auto& item : (*invocation_it)->spans) {
                const StreamSpan& span = item.second;
                CUcontext popped = nullptr;
                float duration_ms = 0.0F;
                api_.ctx_push_current(span.context);
                const CUresult result = api_.event_elapsed(&duration_ms, span.start, span.end);
                api_.ctx_pop_current(&popped);
                if (result == CUDA_SUCCESS)
                    output_.gpu_span(**invocation_it, span, static_cast<double>(duration_ms) * 1000.0);
                else
                    output_.dropped(**invocation_it);
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    release_events(span, result == CUDA_SUCCESS);
                    --outstanding_spans_;
                }
            }
            invocation_it = pending_.erase(invocation_it);
        }
    }

    void destroy_invocation(const Invocation& invocation) {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& item : invocation.spans) {
            release_events(item.second, false);
            --outstanding_spans_;
        }
    }

    DriverApi api_;
    int active_map_fd_ = -1;
    int live_map_fd_ = -1;
    std::mutex mu_;
    std::unordered_map<InvocationKey, std::shared_ptr<Invocation>, InvocationKeyHash> invocations_;
    std::vector<std::shared_ptr<Invocation>> pending_;
    std::unordered_map<CUcontext, std::vector<std::pair<CUevent, CUevent>>> event_pool_;
    size_t outstanding_spans_ = 0;
    Output output_;
    std::atomic<bool> worker_started_{false};
    std::atomic<bool> stop_{false};
    std::thread worker_;
};

Recorder& recorder() {
    static Recorder instance;
    return instance;
}

thread_local bool inside_launch = false;

template <typename Function, typename... Args>
auto intercept_launch(Function real, CUstream stream, Args... args) -> decltype(real(args...)) {
    if (!real)
        return static_cast<decltype(real(args...))>(CUDA_ERROR_NOT_INITIALIZED);
    if (inside_launch || !recorder().enabled())
        return real(args...);
    inside_launch = true;
    const LaunchToken token = recorder().before_launch(stream);
    auto result = real(args...);
    recorder().after_launch(stream, token);
    inside_launch = false;
    return result;
}

}  // namespace

namespace {

using DriverLaunchFn = CUresult (*)(
    CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream, void**, void**);
#if CUDA_VERSION >= 12000
using DriverLaunchExFn = CUresult (*)(const CUlaunchConfig*, CUfunction, void**, void**);
#endif
using RuntimeLaunchFn = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
#if CUDART_VERSION >= 12000
using RuntimeLaunchExFn = cudaError_t (*)(const cudaLaunchConfig_t*, const void*, void**);
#endif

std::atomic<Elf64_Addr> real_cu_launch_kernel{0};
std::atomic<Elf64_Addr> real_cu_launch_kernel_ptsz{0};
#if CUDA_VERSION >= 12000
std::atomic<Elf64_Addr> real_cu_launch_kernel_ex{0};
std::atomic<Elf64_Addr> real_cu_launch_kernel_ex_ptsz{0};
#endif
std::atomic<Elf64_Addr> real_cuda_launch_kernel{0};
std::atomic<Elf64_Addr> real_cuda_launch_kernel_ptsz{0};
std::atomic<Elf64_Addr> real_cuda_launch_cooperative_kernel{0};
std::atomic<Elf64_Addr> real_cuda_launch_cooperative_kernel_ptsz{0};
#if CUDART_VERSION >= 12000
std::atomic<Elf64_Addr> real_cuda_launch_kernel_ex_c{0};
std::atomic<Elf64_Addr> real_cuda_launch_kernel_ex_c_ptsz{0};
#endif

template <typename Fn>
Fn audited_function(const std::atomic<Elf64_Addr>& address) {
    return reinterpret_cast<Fn>(address.load(std::memory_order_acquire));
}

CUresult call_driver_launch(const std::atomic<Elf64_Addr>& address,
                            CUfunction f,
                            unsigned int gx,
                            unsigned int gy,
                            unsigned int gz,
                            unsigned int bx,
                            unsigned int by,
                            unsigned int bz,
                            unsigned int shared,
                            CUstream stream,
                            void** params,
                            void** extra) {
    return intercept_launch(audited_function<DriverLaunchFn>(address), stream, f, gx, gy, gz, bx, by, bz, shared, stream, params, extra);
}

cudaError_t call_runtime_launch(
    const std::atomic<Elf64_Addr>& address, const void* f, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    return intercept_launch(
        audited_function<RuntimeLaunchFn>(address), reinterpret_cast<CUstream>(stream), f, grid, block, args, shared, stream);
}

}  // namespace

extern "C" CUresult cuLaunchKernel(CUfunction f,
                                   unsigned int gx,
                                   unsigned int gy,
                                   unsigned int gz,
                                   unsigned int bx,
                                   unsigned int by,
                                   unsigned int bz,
                                   unsigned int shared,
                                   CUstream stream,
                                   void** params,
                                   void** extra) {
    return call_driver_launch(real_cu_launch_kernel, f, gx, gy, gz, bx, by, bz, shared, stream, params, extra);
}

extern "C" CUresult cuLaunchKernel_ptsz(CUfunction f,
                                        unsigned int gx,
                                        unsigned int gy,
                                        unsigned int gz,
                                        unsigned int bx,
                                        unsigned int by,
                                        unsigned int bz,
                                        unsigned int shared,
                                        CUstream stream,
                                        void** params,
                                        void** extra) {
    return call_driver_launch(real_cu_launch_kernel_ptsz, f, gx, gy, gz, bx, by, bz, shared, stream, params, extra);
}

#if CUDA_VERSION >= 12000
extern "C" CUresult cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f, void** params, void** extra) {
    const CUstream stream = config ? config->hStream : nullptr;
    return intercept_launch(audited_function<DriverLaunchExFn>(real_cu_launch_kernel_ex), stream, config, f, params, extra);
}

extern "C" CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig* config, CUfunction f, void** params, void** extra) {
    const CUstream stream = config ? config->hStream : nullptr;
    return intercept_launch(audited_function<DriverLaunchExFn>(real_cu_launch_kernel_ex_ptsz), stream, config, f, params, extra);
}
#endif

extern "C" cudaError_t cudaLaunchKernel(const void* f, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    return call_runtime_launch(real_cuda_launch_kernel, f, grid, block, args, shared, stream);
}

extern "C" cudaError_t cudaLaunchKernel_ptsz(const void* f, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    return call_runtime_launch(real_cuda_launch_kernel_ptsz, f, grid, block, args, shared, stream);
}

extern "C" cudaError_t cudaLaunchCooperativeKernel(const void* f, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    return call_runtime_launch(real_cuda_launch_cooperative_kernel, f, grid, block, args, shared, stream);
}

extern "C" cudaError_t cudaLaunchCooperativeKernel_ptsz(
    const void* f, dim3 grid, dim3 block, void** args, size_t shared, cudaStream_t stream) {
    return call_runtime_launch(real_cuda_launch_cooperative_kernel_ptsz, f, grid, block, args, shared, stream);
}

#if CUDART_VERSION >= 12000
extern "C" cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* config, const void* f, void** args) {
    const CUstream stream = config ? reinterpret_cast<CUstream>(config->stream) : nullptr;
    return intercept_launch(audited_function<RuntimeLaunchExFn>(real_cuda_launch_kernel_ex_c), stream, config, f, args);
}

extern "C" cudaError_t cudaLaunchKernelExC_ptsz(const cudaLaunchConfig_t* config, const void* f, void** args) {
    const CUstream stream = config ? reinterpret_cast<CUstream>(config->stream) : nullptr;
    return intercept_launch(audited_function<RuntimeLaunchExFn>(real_cuda_launch_kernel_ex_c_ptsz), stream, config, f, args);
}
#endif

namespace {

constexpr uintptr_t kDeepEpAuditCookie = 0x44504550UL;

bool is_target_object(const char* object_path) {
    const char* target_path = getenv("DEEPEP_CAPTURE_LIBRARY");
    if (!target_path || !object_path || object_path[0] == '\0')
        return false;
    struct stat target_stat{};
    struct stat object_stat{};
    return stat(target_path, &target_stat) == 0 && stat(object_path, &object_stat) == 0 && target_stat.st_dev == object_stat.st_dev &&
        target_stat.st_ino == object_stat.st_ino;
}

Elf64_Addr bind_launch_symbol(const char* name, Elf64_Addr original) {
#define BIND_AUDITED_SYMBOL(symbol_name, storage, wrapper)  \
    if (strcmp(name, symbol_name) == 0) {                   \
        storage.store(original, std::memory_order_release); \
        return reinterpret_cast<Elf64_Addr>(&wrapper);      \
    }

    BIND_AUDITED_SYMBOL("cuLaunchKernel", real_cu_launch_kernel, cuLaunchKernel)
    BIND_AUDITED_SYMBOL("cuLaunchKernel_ptsz", real_cu_launch_kernel_ptsz, cuLaunchKernel_ptsz)
#if CUDA_VERSION >= 12000
    BIND_AUDITED_SYMBOL("cuLaunchKernelEx", real_cu_launch_kernel_ex, cuLaunchKernelEx)
    BIND_AUDITED_SYMBOL("cuLaunchKernelEx_ptsz", real_cu_launch_kernel_ex_ptsz, cuLaunchKernelEx_ptsz)
#endif
    BIND_AUDITED_SYMBOL("cudaLaunchKernel", real_cuda_launch_kernel, cudaLaunchKernel)
    BIND_AUDITED_SYMBOL("cudaLaunchKernel_ptsz", real_cuda_launch_kernel_ptsz, cudaLaunchKernel_ptsz)
    BIND_AUDITED_SYMBOL("cudaLaunchCooperativeKernel", real_cuda_launch_cooperative_kernel, cudaLaunchCooperativeKernel)
    BIND_AUDITED_SYMBOL("cudaLaunchCooperativeKernel_ptsz", real_cuda_launch_cooperative_kernel_ptsz, cudaLaunchCooperativeKernel_ptsz)
#if CUDART_VERSION >= 12000
    BIND_AUDITED_SYMBOL("cudaLaunchKernelExC", real_cuda_launch_kernel_ex_c, cudaLaunchKernelExC)
    BIND_AUDITED_SYMBOL("cudaLaunchKernelExC_ptsz", real_cuda_launch_kernel_ex_c_ptsz, cudaLaunchKernelExC_ptsz)
#endif

#undef BIND_AUDITED_SYMBOL
    return original;
}

}  // namespace

extern "C" unsigned int la_version(unsigned int version) {
    return version >= LAV_CURRENT ? LAV_CURRENT : 0;
}

extern "C" unsigned int la_objopen(struct link_map* map, Lmid_t, uintptr_t* cookie) {
    if (is_target_object(map ? map->l_name : nullptr)) {
        *cookie = kDeepEpAuditCookie;
        return LA_FLG_BINDFROM | LA_FLG_BINDTO;
    }
    *cookie = 0;
    // Only the target is a binding source. Other DSOs are possible providers
    // of CUDA symbols, so the loader may report target -> provider bindings.
    return LA_FLG_BINDTO;
}

extern "C" Elf64_Addr la_symbind64(
    Elf64_Sym* symbol, unsigned int, uintptr_t* ref_cookie, uintptr_t*, unsigned int*, const char* symbol_name) {
    if (!ref_cookie || *ref_cookie != kDeepEpAuditCookie || !symbol || !symbol_name)
        return symbol ? symbol->st_value : 0;
    return bind_launch_symbol(symbol_name, symbol->st_value);
}
