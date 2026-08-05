import importlib.util
import os
import pathlib
import tempfile
import unittest
import uuid
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("capture", ROOT / "capture.py")
CAPTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAPTURE)


class CaptureTest(unittest.TestCase):
    def test_abi_sizes_match_cpp_layout(self):
        self.assertEqual(CAPTURE.HEADER.size, 64)
        self.assertEqual(CAPTURE.RECORD.size, 176)

    def test_bpf_source_has_nested_call_lifetime_maps(self):
        source = CAPTURE.bpf_source([
            ("_Z8dispatchv", "dispatch()", 1),
            ("_Z7combinev", "combine()", 2),
        ])
        self.assertIn("int enter_1", source)
        self.assertIn("int exit_2", source)
        self.assertIn("live_calls.update(&value.call_id", source)
        self.assertIn("active_calls.update(&pid_tgid", source)

    def test_launch_environment_uses_audit_not_preload(self):
        env = CAPTURE.configure_launch_environment(
            {"LD_AUDIT": "/existing/audit.so", "UNCHANGED": "yes"},
            "/capture/libdeepep_cuda_audit.so", "/deep_ep/_C.so",
            "/sys/fs/bpf/active", "/sys/fs/bpf/live", "session-1",
            "/tmp/capture.jsonl",
        )
        self.assertNotIn("LD_PRELOAD", env)
        self.assertEqual(
            env["LD_AUDIT"],
            "/capture/libdeepep_cuda_audit.so:/existing/audit.so",
        )
        self.assertEqual(env["DEEPEP_CAPTURE_LIBRARY"], "/deep_ep/_C.so")
        self.assertEqual(env["UNCHANGED"], "yes")

    def test_ring_overwrite_and_sequence(self):
        session = "test-" + uuid.uuid4().hex
        pid = 999999
        with tempfile.TemporaryDirectory() as tmp_dir, \
                mock.patch.object(CAPTURE, "CAPACITY", 2), \
                mock.patch.dict(os.environ, {"DEEPEP_CAPTURE_SHM_DIR": tmp_dir}):
            ring = CAPTURE.RingWriter(session, pid)
            try:
                empty = [0, 7, 1, 2, 3, 4.0, 1, 1, pid, pid, 9, 0, 1, 0, b"dispatch"]
                for _ in range(3):
                    ring.write(empty.copy())
                header = CAPTURE.HEADER.unpack_from(ring.mm)
                self.assertEqual(header[4], 3)
                self.assertEqual(header[5], 1)
            finally:
                path = ring.path
                ring.close()
                pathlib.Path(path).unlink()


if __name__ == "__main__":
    unittest.main()
