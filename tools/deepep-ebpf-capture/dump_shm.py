#!/usr/bin/env python3
"""Print a stable JSON snapshot of a DeepEP capture mmap ring."""

import argparse
import fcntl
import json
import mmap
import os
import struct


HEADER = struct.Struct("<IIIIQQ32s")
RECORD = struct.Struct("<QQQQQdIIIIIiII96s")
TYPES = {1: "cpu_enter", 2: "cpu_exit", 3: "gpu_span", 4: "gpu_dropped"}
OPS = {1: "dispatch", 2: "combine"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ring")
    args = parser.parse_args()
    fd = os.open(args.ring, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        magic, version, record_size, capacity, head, overwritten, _ = HEADER.unpack_from(mm)
        if magic != 0x44504550 or version != 1 or record_size != RECORD.size:
            raise SystemExit("not a supported DeepEP capture ring")
        start = max(0, head - capacity)
        for sequence in range(start, head):
            offset = HEADER.size + (sequence % capacity) * record_size
            fields = RECORD.unpack_from(mm, offset)
            if fields[0] != sequence:
                continue
            symbol = fields[14].split(b"\0", 1)[0].decode(errors="replace")
            print(json.dumps({
                "sequence": fields[0], "call_id": fields[1],
                "cpu_timestamp_ns": fields[2], "cpu_end_ns": fields[3],
                "stream": fields[4], "gpu_duration_us": fields[5],
                "type": TYPES.get(fields[6], fields[6]),
                "op": OPS.get(fields[7], fields[7]), "pid": fields[8],
                "tid": fields[9], "symbol_id": fields[10], "device": fields[11],
                "depth": fields[12], "flags": fields[13], "symbol": symbol,
                "ring_overwritten_records": overwritten,
            }, separators=(",", ":")))
        mm.close()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


if __name__ == "__main__":
    main()
