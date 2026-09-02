# Copyright 2024-2025 evaluate-code-watermark.
#
# Tests for the sandboxed HumanEvalPack C++ runner.

import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.tools.cpp_exec import (  # noqa: E402
    CppSandboxConfig,
    compute_cpp_pass_at_k,
    run_cpp_program,
)

HAS_GPP = shutil.which("g++") is not None

FAST_CONFIG = CppSandboxConfig(
    address_space_bytes=1024**3,
    cpu_seconds=2,
    wall_seconds=6.0,
    compile_seconds=60.0,
    output_bytes=64 * 1024,
)

PASSING = """
#include<cassert>
int add(int a, int b){ return a + b; }
int main(){ assert(add(2, 3) == 5); return 0; }
"""

FAILING_ASSERT = """
#include<cassert>
int add(int a, int b){ return a * b; }
int main(){ assert(add(2, 3) == 5); return 0; }
"""

COMPILE_ERROR = """
int main(){ this is not c++ }
"""

# Mirrors the real failure mode: unsigned underflow makes the loop bound
# enormous and indexes far out of bounds.
RUNAWAY = """
#include<vector>
using namespace std;
int main(){
    vector<int> v = {1};
    long long acc = 0;
    for (size_t i = 0; i < v.size() - 2; i++) { acc += i; }
    return acc == 0 ? 0 : 0;
}
"""


@unittest.skipUnless(HAS_GPP, "g++ not available")
class TestCppSandbox(unittest.TestCase):
    def test_correct_program_passes(self):
        self.assertEqual(run_cpp_program(PASSING, FAST_CONFIG), "passed")

    def test_failed_assert_is_not_passed(self):
        status = run_cpp_program(FAILING_ASSERT, FAST_CONFIG)
        self.assertNotEqual(status, "passed")
        self.assertTrue(status.startswith("failed"))

    def test_compile_error_reported(self):
        status = run_cpp_program(COMPILE_ERROR, FAST_CONFIG)
        self.assertIn("compilation error", status)

    def test_runaway_is_bounded_and_leaves_no_orphan(self):
        before = _child_process_count()
        start = time.monotonic()
        status = run_cpp_program(RUNAWAY, FAST_CONFIG)
        elapsed = time.monotonic() - start

        self.assertNotEqual(status, "passed")
        # Must be stopped by the CPU/wall ceiling, not run unbounded.
        self.assertLess(elapsed, FAST_CONFIG.wall_seconds + 15)

        time.sleep(1)
        self.assertLessEqual(_child_process_count(), before)

    def test_pass_at_k_shape_matches_octopack(self):
        predictions = [[PASSING, FAILING_ASSERT], [PASSING, PASSING]]
        references = ["", ""]
        scores, results = compute_cpp_pass_at_k(
            predictions, references, k=[1, 2], num_workers=2, config=FAST_CONFIG
        )
        self.assertEqual(set(scores), {"pass@1", "pass@2"})
        self.assertAlmostEqual(scores["pass@1"], 0.75)
        self.assertAlmostEqual(scores["pass@2"], 1.0)
        self.assertEqual(sorted(results), [0, 1])
        self.assertEqual(len(results[0]), 2)
        self.assertIn("passed", results[0][0][1])

    def test_k_larger_than_samples_is_skipped(self):
        scores, _ = compute_cpp_pass_at_k(
            [[PASSING]], [""], k=[1, 10], num_workers=1, config=FAST_CONFIG
        )
        self.assertEqual(set(scores), {"pass@1"})


def _child_process_count() -> int:
    out = subprocess.run(
        ["pgrep", "-P", str(os.getpid())], capture_output=True, text=True
    )
    return len([line for line in out.stdout.splitlines() if line.strip()])


if __name__ == "__main__":
    unittest.main()
