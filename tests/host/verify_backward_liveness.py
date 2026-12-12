#!/usr/bin/env python3
"""Run the actual scheduler on CPU and check a bounded pipeline dependency graph.

No Torch/CUDA required. This verifies enumerated scheduler traces, not PTX memory
ordering, distributed progress, arbitrary inputs, or complete GPU liveness.
BM32/64 checks describe scheduler arithmetic only: current backward MN-major TMA
requires BM128/256. GPU option acceptance must be validated separately.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import tempfile

from backward_dag import check


def host_header(include):
    forward = (include / "scheduler/moe_forward.cuh").read_text()
    backward = (include / "scheduler/moe_backward.cuh").read_text()
    declaration = forward.index("moe_pass_end(")
    start = forward.rfind("template", 0, declaration)
    opening = forward.index("{", declaration)
    depth = 1
    end = opening + 1
    while depth:
        depth += (forward[end] == "{") - (forward[end] == "}")
        end += 1
    function = forward[start:end]
    backward = re.sub(r"^\s*#(?:include\b[^\n]*|pragma once)[^\n]*", "", backward, flags=re.M)
    prelude = """#pragma once
#include <cstdint>
#define CUTLASS_DEVICE
#define MEGAMOK_STATIC_ASSERT static_assert
struct { uint32_t x = 0; } blockIdx;
template <typename T> T __ldg(const T* p) { return *p; }
namespace megamok::sched {
"""
    return prelude + function + "\n}\n" + backward


def gu_phases(case, epilogue_threads):
    """Check finite-slot GU generations across each actor's B1 tiles and passes.

    Source uses n=gu_chunk+c; slots n%2 and wait phase (n/2)&1.
    Refill c+2 follows the warpgroup's chunk-consumption barrier. At tile
    transitions, existing epilogue synchronization drains scratch consumers.
    This arithmetic check does not prove those hardware fences are sufficient.
    """
    wg_rows = case["bm"] // (epilogue_threads // 128)
    assert wg_rows % 32 == 0
    chunks = wg_rows // 16
    generations = [[0, 0] for _ in range(case["sms"] // 2)]
    counters = [0] * len(generations)
    transactions = 0
    for _, _, cluster, phase, *_ in case["tasks"]:
        if phase != 1:
            continue
        base = counters[cluster]
        pending = set(range(min(2, chunks)))
        for c in range(chunks):
            assert c in pending
            slot = (base + c) % 2
            phase = ((base + c) // 2) & 1
            assert phase == (generations[cluster][slot] & 1)
            generations[cluster][slot] += 1
            pending.remove(c)
            if c + 2 < chunks:
                pending.add(c + 2)
            transactions += 1
        assert not pending
        counters[cluster] += chunks
    return transactions * (epilogue_threads // 128) * 2  # warpgroups and both CTAs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-mutations", action="store_true",
                        help="Confirm the actual-source checker rejects late replay and missing empty-CTA arrivals")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    include = here.parents[1] / "megamok/include/megamok"
    scheduler = include / "scheduler/moe_backward.cuh"
    implementation = include / "impls/sm100_bf16_moe_backward.cuh"
    source = implementation.read_text()
    # Fail closed if the modeled generation/slot protocol has changed.
    for pattern in [r"kNumGuSlots\s*=\s*2", r"kGuChunkRows\s*=\s*16",
                    r"gu_chunk\s*\+=\s*kNumChunks",
                    r"gu_barrier\(gu_chunk \+ c\)->wait\(\(\(gu_chunk \+ c\) / kNumGuSlots\) & 1\)"]:
        assert re.search(pattern, source), f"GU model requires review: {pattern}"
    reports = []
    mutations = []
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="megamok-scheduler-") as directory:
        temp = Path(directory)
        header = host_header(include)
        (temp / "scheduler_host.hpp").write_text(header)
        compiler = os.environ.get("CXX", "c++")
        for lookahead in [True, False]:
            executable = temp / ("lookahead" if lookahead else "no_lookahead")
            command = [compiler, "-std=c++17", "-O2", "-Wno-unknown-pragmas", "-I", str(temp),
                       str(here / "backward_scheduler.cpp"), "-o", str(executable)]
            if not lookahead:
                command.insert(1, "-DMEGAMOK_NO_LOOKAHEAD")
            subprocess.run(command, check=True, capture_output=True, text=True)
            result = subprocess.run([str(executable), "emit"], check=True, capture_output=True, text=True)
            graphs = nodes = edges = gu_transactions = cases = 0
            for line in result.stdout.splitlines():
                case = json.loads(line)
                cases += 1
                for stages in [4, 5]:
                    for pull_x in [False, True]:
                        n, e = check(case, stages, pull_x)
                        graphs += 1
                        nodes += n
                        edges += e
                for threads in [128, 256]:
                    if case["bm"] % (threads // 128 * 32) == 0:
                        gu_transactions += gu_phases(case, threads)
            reports.append(dict(lookahead=lookahead, enumeration=result.stderr.strip(), representative_cases=cases,
                                graphs=graphs, nodes=nodes, edges=edges, cycles=0,
                                gu_transactions_checked=gu_transactions))
        if args.check_mutations:
            start = header.index("        // A replayed pass recomputes its gate / up first")
            end = header.index("        // One wave ahead:", start)
            replay = header[start:end]
            late = header[:start] + header[end:]
            end_visit = late.rindex("    }\n};")
            late = late[:end_visit] + replay + late[end_visit:]
            missing = header.replace("            visit_pass(func,",
                                     "            const uint32_t pass_start = next;\n            visit_pass(func,")
            missing = missing.replace("            pass_end(q);", "            if (next != pass_start) pass_end(q);")
            assert missing != header and late != header
            for name, mutated in [("late_replay", late), ("missing_empty_cta_arrivals", missing)]:
                (temp / "scheduler_host.hpp").write_text(mutated)
                executable = temp / name
                subprocess.run([compiler, "-std=c++17", "-O2", "-Wno-unknown-pragmas", "-I", str(temp),
                                str(here / "backward_scheduler.cpp"), "-o", str(executable)],
                               check=True, capture_output=True, text=True)
                result = subprocess.run([str(executable)], capture_output=True, text=True)
                assert result.returncode != 0 and "Assertion" in result.stderr, (name, result)
                mutations.append(dict(name=name, rejected=True, returncode=result.returncode))
    record = dict(scope=__doc__, scheduler_sha256=hashlib.sha256(scheduler.read_bytes()).hexdigest(),
                  implementation_sha256=hashlib.sha256(implementation.read_bytes()).hexdigest(),
                  reports=reports, mutation_checks=mutations)
    if args.out:
        args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
