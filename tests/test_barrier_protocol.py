"""Compile the actual counter comparison on the host; no PyTorch or GPU is required."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class BarrierCounterTests(unittest.TestCase):
    def test_counter_order_across_uint32_wrap(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("a C++ compiler is required")
        include_dir = Path(__file__).resolve().parents[1] / "csrc"
        source = r"""
#include "barrier_state.cuh"
#include <cassert>
#include <limits>

using utils::barrier_all::target_reached;

int main() {
    // Crossing the signed boundary is not a uint32 wrap; both must compare correctly.
    for (uint32_t target : {0u, 1u, 64u, 0x7fffffffu, 0x80000000u, 0xfffffff8u, 0xffffffffu}) {
        for (int distance = -64; distance <= 64; ++distance) {
            const uint32_t value = target + static_cast<uint32_t>(distance);
            assert(target_reached(value, target) == (distance >= 0));
        }
    }
    // A delayed rank must keep its peers in the wrapping barrier until its signal arrives.
    for (uint32_t ep_size : {4u, 8u, 16u, 32u, 64u}) {
        uint32_t counter = uint32_t{0} - ep_size;
        const uint32_t previous_target = counter;
        for (uint32_t rank = 0; rank < ep_size - 1; ++rank) {
            ++counter;
            assert(target_reached(counter, previous_target));
            assert(!target_reached(counter, 0u));
        }
        ++counter;  // the delayed rank signals, wrapping the counter to zero
        assert(counter == 0u && target_reached(counter, 0u));
        assert(target_reached(counter, previous_target));
        assert(!target_reached(counter, ep_size));
        counter += ep_size;
        assert(target_reached(counter, ep_size));
    }
}
"""
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / "barrier_counter.cpp"
            binary = Path(directory) / "barrier_counter"
            cpp.write_text("#include <initializer_list>\n" + source)
            subprocess.run([compiler, "-std=c++17", "-I", str(include_dir), str(cpp), "-o", str(binary)],
                           check=True, capture_output=True, text=True)
            subprocess.run([str(binary)], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
