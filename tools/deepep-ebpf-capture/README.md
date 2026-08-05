# DeepEP eBPF/CUDA capture

This tool records selected DeepEP host functions whose demangled name contains
`dispatch` or `combine`. It assigns a session-wide call id with an eBPF
uprobe/uretprobe and records non-blocking CUDA events around the GPU launches
made while that call is active.

It deliberately has two parts:

1. `capture.py` uses eBPF to identify and number DeepEP calls. eBPF cannot call
   a userspace CUDA API from a uprobe.
2. `libdeepep_cuda_audit.so` is loaded with `LD_AUDIT`. The ELF loader redirects
   CUDA launch bindings only when the referring DSO is the exact DeepEP
   extension inode passed by `--library`. PyTorch, NCCL, and other DSOs keep
   their original CUDA bindings and never enter the capture wrapper. The audit
   module reads the current eBPF call id and records a start/end event on each
   launch stream. A helper thread uses `cuEventQuery` and
   `cuEventElapsedTime`; it never calls `cuEventSynchronize`.

Recording an event on a stream is asynchronous with respect to the CPU. No
stream wait or device synchronization is inserted, so compute/communication
overlap is retained. There is still a small launch-path cost: two event records
for the first launch on a stream and one re-record of the end event for each
subsequent launch.

## Build on the GPU host

Requirements are Linux with the glibc dynamic loader, CUDA 12, BCC (including
its Python package), a kernel with uprobes and BPF map pinning, `nm`, and
`c++filt`. `LD_AUDIT` is a glibc interface; musl-based containers need a
target-DSO GOT patcher instead.

```bash
cd tools/deepep-ebpf-capture
make CUDA_HOME=/usr/local/cuda
python3 -m unittest discover -s tests -v
```

## Run

The recommended mode launches the workload so the ELF audit module is present
from process startup:

```bash
sudo -E ./capture.py \
  --library /path/to/deep_ep/_C.cpython-310-x86_64-linux-gnu.so \
  --output /tmp/deepep-capture.jsonl \
  --audit-library ./build/libdeepep_cuda_audit.so \
  -- torchrun --nproc-per-node=8 your_model.py
```

Use `--list-symbols` first to inspect exactly which functions will be attached.
The default selects the public legacy `Buffer` and elastic `ElasticBuffer`
methods containing `dispatch` or `combine`. Use `--symbol-regex` to change it.
For example, to deliberately include every generated helper and kernel stub:

```bash
sudo -E ./capture.py --library /path/to/_C.so --list-symbols \
  --symbol-regex '(dispatch|combine)'
```

Attaching to an already running process is CPU-only because `LD_AUDIT` cannot
be retroactively added safely:

```bash
sudo ./capture.py --library /path/to/_C.so --pid 12345 \
  --output /tmp/deepep-capture.jsonl
```

## Output

The append-only JSONL file contains `cpu_enter`, `cpu_exit`, `gpu_span`, and
`gpu_dropped` records joined by `call_id`. GPU spans are emitted per CUDA
stream. `gpu_duration_us` is a CUDA-event duration; `cpu_timestamp_ns` and
`cpu_end_ns` are enqueue-side monotonic timestamps and are not presented as
absolute GPU timestamps.

The same fixed-size records are written to a circular mmap file:

```text
/dev/shm/deepep-capture-<session>-<pid>.ring
```

The header and record ABI are in `include/deepep_capture_abi.h`. The ring is
for live readers and can overwrite old records; JSONL is the durable source.
`dump_shm.py` prints a stable snapshot of a ring.

## Semantics and limitations

- A call with no intercepted CUDA launch still has CPU enter/exit records.
- Nested matching functions get independent ids. A kernel belongs to the
  innermost active matching call, preventing double accounting.
- A multi-stream call produces one GPU span per stream. Summing those spans is
  usually wrong because they may overlap.
- The end event is re-recorded after every launch. CUDA defines the most recent
  record as the event state, so the final record follows the last intercepted
  launch on that stream.
- Driver launches (`cuLaunchKernel`, `cuLaunchKernelEx`) and common runtime
  launches referenced directly by the DeepEP extension are covered. A launch
  made inside NCCL, NVSHMEM, PyTorch, or another dependency keeps that DSO's
  original binding and is intentionally not intercepted. CUDA Graph replay is
  likewise reported only in the CPU records in this version.
- The audit module never waits for the GPU. If its bounded pending queue/event
  pool is exhausted, it emits `gpu_dropped` rather than synchronizing or
  perturbing the workload.

## eBPF, LD_PRELOAD, and LD_AUDIT

| Mechanism | Observation/interception point | Scope in this tool | Can call CUDA? |
|---|---|---|---|
| eBPF uprobe | Kernel-side probe on an ELF symbol address | Only symbols in the exact DeepEP `_C.so` | No |
| `LD_PRELOAD` | Global ELF symbol precedence for the process | Would see matching calls from every DSO | Yes |
| `LD_AUDIT` | Dynamic loader binding callback with both referring and defining DSO | Redirects only `DeepEP _C.so -> CUDA` bindings | Yes |

eBPF supplies low-overhead call boundaries, nesting, CPU timestamps, and the
session-wide `call_id`. It cannot invoke `cuEventRecord` because a uprobe runs
in kernel context. `LD_PRELOAD` can invoke CUDA but is process-global, so even
non-DeepEP launches would pass through its wrapper. `LD_AUDIT` retains the
userspace CUDA capability while allowing the referring object to be checked;
that is why it is used for strict DeepEP-only interception.
