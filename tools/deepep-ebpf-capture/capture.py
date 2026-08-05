#!/usr/bin/env python3
"""Attach DeepEP dispatch/combine uprobes and optionally launch a CUDA target."""

import argparse
import ctypes as ct
import fcntl
import json
import mmap
import os
import pathlib
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import uuid

try:
    from bcc import BPF
except ImportError:
    BPF = None


SHM_MAGIC = 0x44504550
ABI_VERSION = 1
CAPACITY = 65536
HEADER = struct.Struct("<IIIIQQ32s")
RECORD = struct.Struct("<QQQQQdIIIIIiII96s")
CPU_ENTER = 1
CPU_EXIT = 2
OP_NAMES = {1: "dispatch", 2: "combine"}


class BpfEvent(ct.Structure):
    _fields_ = [
        ("call_id", ct.c_uint64),
        ("timestamp_ns", ct.c_uint64),
        ("cpu_enter_ns", ct.c_uint64),
        ("pid_tgid", ct.c_uint64),
        ("symbol_id", ct.c_uint32),
        ("op", ct.c_uint32),
        ("depth", ct.c_uint32),
        ("kind", ct.c_uint32),
    ]


def discover_symbols(library: str, pattern: str):
    nm = shutil.which("nm")
    cxxfilt = shutil.which("c++filt")
    if not nm or not cxxfilt:
        raise RuntimeError("nm and c++filt are required")
    proc = subprocess.run(
        [nm, "-an", "--defined-only", library],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    mangled = []
    seen = set()
    for line in proc.stdout.splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[-2].lower() not in {"t", "w"}:
            continue
        name = fields[-1]
        if name not in seen:
            seen.add(name)
            mangled.append(name)
    demangled_proc = subprocess.run(
        [cxxfilt], input="\n".join(mangled) + "\n", check=True, text=True,
        stdout=subprocess.PIPE,
    )
    regex = re.compile(pattern, re.IGNORECASE)
    result = []
    for raw, pretty in zip(mangled, demangled_proc.stdout.splitlines()):
        if regex.search(pretty):
            function_head = pretty.split("(", 1)[0].lower()
            op = 1 if function_head.rfind("dispatch") > function_head.rfind("combine") else 2
            result.append((raw, pretty, op))
    return result


def bpf_source(symbols):
    probes = []
    for symbol_id, (_, _, op) in enumerate(symbols, 1):
        probes.append(
            f"int enter_{symbol_id}(struct pt_regs *ctx) "
            f"{{ return trace_enter(ctx, {symbol_id}, {op}); }}\n"
            f"int exit_{symbol_id}(struct pt_regs *ctx) "
            f"{{ return trace_exit(ctx, {symbol_id}); }}"
        )
    return r"""
#include <uapi/linux/ptrace.h>

struct active_call {
    u64 call_id;
    u64 cpu_enter_ns;
    u32 symbol_id;
    u32 op;
    u32 depth;
    u32 reserved;
};

struct stack_key {
    u64 pid_tgid;
    u32 depth;
};

struct trace_event {
    u64 call_id;
    u64 timestamp_ns;
    u64 cpu_enter_ns;
    u64 pid_tgid;
    u32 symbol_id;
    u32 op;
    u32 depth;
    u32 kind;
};

BPF_HASH(active_calls, u64, struct active_call, 65536);
BPF_HASH(live_calls, u64, struct active_call, 131072);
BPF_HASH(call_stack, struct stack_key, struct active_call, 131072);
BPF_HASH(thread_depth, u64, u32, 65536);
BPF_ARRAY(call_sequence, u64, 1);
BPF_PERF_OUTPUT(trace_events);

static __always_inline int trace_enter(struct pt_regs *ctx, u32 symbol_id, u32 op) {
    u64 pid_tgid = bpf_get_current_pid_tgid();
    u32 zero = 0;
    u64 *sequence = call_sequence.lookup(&zero);
    if (!sequence)
        return 0;

    u32 depth = 1;
    u32 *old_depth = thread_depth.lookup(&pid_tgid);
    if (old_depth)
        depth = *old_depth + 1;

    struct active_call value = {};
    value.call_id = __sync_fetch_and_add(sequence, 1) + 1;
    value.cpu_enter_ns = bpf_ktime_get_ns();
    value.symbol_id = symbol_id;
    value.op = op;
    value.depth = depth;

    struct stack_key key = {.pid_tgid = pid_tgid, .depth = depth};
    call_stack.update(&key, &value);
    live_calls.update(&value.call_id, &value);
    thread_depth.update(&pid_tgid, &depth);
    active_calls.update(&pid_tgid, &value);

    struct trace_event event = {};
    event.call_id = value.call_id;
    event.timestamp_ns = value.cpu_enter_ns;
    event.cpu_enter_ns = value.cpu_enter_ns;
    event.pid_tgid = pid_tgid;
    event.symbol_id = symbol_id;
    event.op = op;
    event.depth = depth;
    event.kind = 1;
    trace_events.perf_submit(ctx, &event, sizeof(event));
    return 0;
}

static __always_inline int trace_exit(struct pt_regs *ctx, u32 expected_symbol_id) {
    u64 pid_tgid = bpf_get_current_pid_tgid();
    u32 *depth_ptr = thread_depth.lookup(&pid_tgid);
    if (!depth_ptr || *depth_ptr == 0)
        return 0;
    u32 depth = *depth_ptr;
    struct stack_key key = {.pid_tgid = pid_tgid, .depth = depth};
    struct active_call *value_ptr = call_stack.lookup(&key);
    if (!value_ptr || value_ptr->symbol_id != expected_symbol_id)
        return 0;
    struct active_call value = *value_ptr;

    struct trace_event event = {};
    event.call_id = value.call_id;
    event.timestamp_ns = bpf_ktime_get_ns();
    event.cpu_enter_ns = value.cpu_enter_ns;
    event.pid_tgid = pid_tgid;
    event.symbol_id = value.symbol_id;
    event.op = value.op;
    event.depth = depth;
    event.kind = 2;
    trace_events.perf_submit(ctx, &event, sizeof(event));

    call_stack.delete(&key);
    live_calls.delete(&value.call_id);
    if (depth == 1) {
        active_calls.delete(&pid_tgid);
        thread_depth.delete(&pid_tgid);
    } else {
        u32 parent_depth = depth - 1;
        struct stack_key parent_key = {.pid_tgid = pid_tgid, .depth = parent_depth};
        struct active_call *parent = call_stack.lookup(&parent_key);
        if (parent)
            active_calls.update(&pid_tgid, parent);
        else
            active_calls.delete(&pid_tgid);
        thread_depth.update(&pid_tgid, &parent_depth);
    }
    return 0;
}
""" + "\n".join(probes)


def configure_launch_environment(base_env, audit_library, library, active_map_path,
                                 live_map_path, session, output):
    """Return the child environment for strict DeepEP-DSO-only auditing."""
    env = base_env.copy()
    audit_library = os.path.realpath(audit_library)
    env["LD_AUDIT"] = audit_library + (":" + env["LD_AUDIT"] if env.get("LD_AUDIT") else "")
    env["DEEPEP_CAPTURE_LIBRARY"] = os.path.realpath(library)
    env["DEEPEP_CAPTURE_ACTIVE_MAP"] = active_map_path
    env["DEEPEP_CAPTURE_LIVE_MAP"] = live_map_path
    env["DEEPEP_CAPTURE_SESSION"] = session
    env["DEEPEP_CAPTURE_OUTPUT"] = os.path.realpath(output)
    return env


class RingWriter:
    def __init__(self, session: str, pid: int):
        ring_dir = os.getenv("DEEPEP_CAPTURE_SHM_DIR", "/dev/shm")
        self.path = os.path.join(ring_dir, f"deepep-capture-{session}-{pid}.ring")
        created = not os.path.exists(self.path)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o660)
        size = HEADER.size + CAPACITY * RECORD.size
        if created or os.fstat(self.fd).st_size != size:
            os.ftruncate(self.fd, size)
        self.mm = mmap.mmap(self.fd, size)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        try:
            magic, version, record_size, capacity, _, _, _ = HEADER.unpack_from(self.mm)
            if (magic, version, record_size, capacity) != (
                    SHM_MAGIC, ABI_VERSION, RECORD.size, CAPACITY):
                self.mm[:HEADER.size] = HEADER.pack(
                    SHM_MAGIC, ABI_VERSION, RECORD.size, CAPACITY, 0, 0, b""
                )
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def write(self, values):
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        try:
            header = list(HEADER.unpack_from(self.mm))
            sequence = header[4]
            values[0] = sequence
            offset = HEADER.size + (sequence % CAPACITY) * RECORD.size
            self.mm[offset:offset + RECORD.size] = RECORD.pack(*values)
            header[4] = sequence + 1
            if sequence >= CAPACITY:
                header[5] += 1
            self.mm[:HEADER.size] = HEADER.pack(*header)
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def close(self):
        self.mm.close()
        os.close(self.fd)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, help="DeepEP extension .so")
    parser.add_argument("--pid", type=int, help="existing target pid (CPU records only)")
    parser.add_argument("--output", default="/tmp/deepep-capture.jsonl")
    parser.add_argument(
        "--audit-library",
        help="built libdeepep_cuda_audit.so",
    )
    parser.add_argument("--session", default=uuid.uuid4().hex[:12])
    parser.add_argument("--list-symbols", action="store_true")
    parser.add_argument(
        "--symbol-regex",
        default=r"deep_ep::(legacy::Buffer|elastic::ElasticBuffer)::[^ (]*(dispatch|combine)",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    return args


def main():
    args = parse_args()
    library = os.path.realpath(args.library)
    symbols = discover_symbols(library, args.symbol_regex)
    if not symbols:
        raise SystemExit("no matching text symbols found; inspect nm output or widen --symbol-regex")
    if args.list_symbols:
        for symbol_id, (raw, pretty, op) in enumerate(symbols, 1):
            print(f"{symbol_id:4d} {OP_NAMES[op]:8s} {raw}  # {pretty}")
        return 0
    if BPF is None:
        raise SystemExit("BCC Python module is required")
    if bool(args.pid) == bool(args.command):
        raise SystemExit("provide exactly one of --pid or a command after --")
    if args.command and not args.audit_library:
        raise SystemExit("launch mode requires --audit-library")

    bpf = BPF(text=bpf_source(symbols))
    attach_pid = args.pid if args.pid else -1
    attached = 0
    for symbol_id, (raw, _, _) in enumerate(symbols, 1):
        try:
            bpf.attach_uretprobe(name=library, sym=raw, fn_name=f"exit_{symbol_id}", pid=attach_pid)
            bpf.attach_uprobe(name=library, sym=raw, fn_name=f"enter_{symbol_id}", pid=attach_pid)
            attached += 1
        except Exception as exc:
            print(f"warning: cannot attach {raw}: {exc}", file=sys.stderr)
    if attached == 0:
        raise SystemExit("none of the matching symbols could be attached")

    pin_dir = pathlib.Path("/sys/fs/bpf/deepep-capture") / args.session
    pin_dir.mkdir(parents=True, exist_ok=False)
    active_map_path = str(pin_dir / "active_calls")
    live_map_path = str(pin_dir / "live_calls")
    bpf["active_calls"].pin(active_map_path)
    bpf["live_calls"].pin(live_map_path)

    output_fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o640)
    rings = {}
    child = None
    stopping = False

    def emit_json(payload):
        os.write(output_fd, (json.dumps(payload, separators=(",", ":")) + "\n").encode())

    def on_event(_cpu, data, _size):
        event = ct.cast(data, ct.POINTER(BpfEvent)).contents
        pid = event.pid_tgid >> 32
        tid = event.pid_tgid & 0xFFFFFFFF
        if args.pid and pid != args.pid:
            return
        raw, pretty, _ = symbols[event.symbol_id - 1]
        record_type = CPU_ENTER if event.kind == 1 else CPU_EXIT
        name = "cpu_enter" if event.kind == 1 else "cpu_exit"
        payload = {
            "type": name,
            "call_id": event.call_id,
            "pid": pid,
            "tid": tid,
            "op": OP_NAMES.get(event.op, "unknown"),
            "symbol_id": event.symbol_id,
            "symbol": pretty,
            "cpu_timestamp_ns": event.timestamp_ns,
            "cpu_enter_ns": event.cpu_enter_ns,
            "cpu_duration_ns": (event.timestamp_ns - event.cpu_enter_ns) if event.kind == 2 else None,
            "depth": event.depth,
        }
        emit_json(payload)
        ring = rings.get(pid)
        if ring is None:
            ring = RingWriter(args.session, pid)
            rings[pid] = ring
        symbol_bytes = pretty.encode()[:95]
        ring.write([
            0, event.call_id, event.timestamp_ns,
            event.timestamp_ns if event.kind == 2 else 0,
            0, 0.0, record_type, event.op, pid, tid, event.symbol_id,
            -1, event.depth, 0, symbol_bytes,
        ])

    def on_lost(cpu, count):
        emit_json({"type": "bpf_lost", "cpu": cpu, "count": count})

    bpf["trace_events"].open_perf_buffer(on_event, lost_cb=on_lost, page_cnt=256)

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True
        if child and child.poll() is None:
            child.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    if args.command:
        env = configure_launch_environment(
            os.environ, args.audit_library, library, active_map_path,
            live_map_path, args.session, args.output,
        )
        child = subprocess.Popen(args.command, env=env)
        print(f"session={args.session} pid={child.pid} output={args.output}", file=sys.stderr)
    else:
        print(f"session={args.session} attached_pid={args.pid} output={args.output} (CPU-only)", file=sys.stderr)

    try:
        while not stopping:
            bpf.perf_buffer_poll(timeout=100)
            if child and child.poll() is not None:
                # Drain exit records and give the audit module recycler a short grace period.
                for _ in range(10):
                    bpf.perf_buffer_poll(timeout=20)
                break
            if args.pid and not pathlib.Path(f"/proc/{args.pid}").exists():
                break
    finally:
        for ring in rings.values():
            ring.close()
        os.close(output_fd)
        try:
            os.unlink(active_map_path)
            os.unlink(live_map_path)
            pin_dir.rmdir()
        except OSError:
            pass
    return child.returncode if child else 0


if __name__ == "__main__":
    raise SystemExit(main())
