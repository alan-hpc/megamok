# MegaMoK

MegaMoK runs a BF16 expert-parallel mixture-of-experts layer on NVIDIA Blackwell GPUs. Each rank owns a subset of the routed SwiGLU experts and a local shared expert. A receiver-side routing table assigns each token to its expert rows. The forward kernel overlaps NVLink token pulls, expert GEMMs and result writes. The backward kernel computes input, router-weight and expert-weight gradients.

## Build

Use Linux, Python 3.12 or later, a C++20 compiler and GNU Make. Install CUDA-enabled PyTorch 2.10 or later (2.x) with a matching CUDA 13.x toolkit and `nvcc` on `PATH`. The kernels target SM100a and SM103a. For multi-GPU execution, all ranks must have peer access in the same NVLink domain.

From a clean Python environment with that PyTorch build installed:

```bash
git clone https://github.com/alan-hpc/megamok.git
cd megamok
python -m pip install 'setuptools>=80' wheel ninja
git clone --depth 1 --branch v4.5.1 https://github.com/NVIDIA/cutlass.git ../cutlass
export MEGAMOK_CUTLASS_DIR="$(cd ../cutlass && pwd)"
PYTHON="$(command -v python)" ./build.sh
python -m pip install --no-deps dist/megamok-*.whl
```

The default wheel builds for both architectures. Set `MEGAMOK_ARCH=SM103` for B300 only or `MEGAMOK_ARCH=SM100` for B200 only. The wheel includes the JIT sources, CUTLASS/CuTe headers and their license. Each new layer shape compiles on first use, so keep the matching toolkit, compiler and Ninja available at runtime. Set `TORCH_EXTENSIONS_DIR` to a writable directory to reuse compiled kernels across runs.

The wheel installs both `megamok` and a BF16 `mok` compatibility package. Use an environment where another distribution does not own the `mok` import name. Build provenance is stored in `megamok/build_info.json`. For a source archive without Git metadata, supply the public source commit through `MEGAMOK_BUILD_COMMIT` and its modification status through `MEGAMOK_BUILD_DIRTY=0` or `1`.

## Run a training step

From the repository root, launch one process per GPU on eight peer-accessible GPUs:

```bash
torchrun --standalone --nproc-per-node=8 examples/train_step.py
```

On eight B300 GPUs, the SM103 wheel built from [`c3eecfa`](https://github.com/alan-hpc/megamok/commit/c3eecfa1e82fa538e2bc22fa34bc6bb55d291d06) completed the example with loss `547.662292` using PyTorch 2.11.0a0, CUDA 13.1 and CUTLASS 4.5.1. A separate BF16 reference comparison used the same shape (512 tokens per rank, H=2048, I=512, 16 routed experts, top-2). Across all eight ranks, relative L1 error (sum of absolute differences divided by sum of absolute reference values) was 0.371% for the output and at most 0.426% across eight gradients, within the 1% tolerance.

The [example](examples/train_step.py) constructs synthetic inputs, initializes the EP process group and calls the low-level training API. For a model integration, use the same call sequence:

1. Call `functional.get_workspace` once per process group and layer shape. All ranks must agree on the local token count, hidden size and top-k.
2. Call `functional.build_schedule` with the current global expert IDs. Each rank builds the destination rows for its local experts.
3. Call `functional.forward` with the input, router weights and expert weights. Retain the returned context, schedule and forward inputs for backward.
4. Pass the upstream gradient to `functional.backward`. It returns the input and router-weight gradients, then the routed gate/up/down and shared gate/up/down weight gradients. The ninth entry is the optional shared output gate gradient.

| Tensor | Dtype | Shape on one rank |
|---|---|---|
| Input and output gradient | BF16 | `[T, H]` |
| Global expert IDs | int32 | `[T, K]`, with `-1` for an unused route |
| Router weights | FP32 | `[T, K]` |
| Shared gate/up, down | BF16 | `[I, H]`, `[H, I]` |
| Routed gate/up, down | BF16 | `[E_local, I, H]`, `[E_local, H, I]` |

Start with `H=2048`. The warp-specialized correctness tests cover `I=512, 1024, 2048`. Larger hidden sizes can exceed the kernel's shared-memory budget. Each rank needs at least 512 tokens in multiples of 256. The scheduler accepts EP sizes 1, 4, 8, 16, 32 and 64. The command above uses EP8, with two routed experts per rank. For EP4, change the process count to four. Keep the number of experts divisible by the EP size and top-k at most 32.

## Workspace and routing

`schedule_capacity_multiplier` controls the receiver-side routing table. With `P` ranks, `T` local tokens and top-k `K`, each rank allocates `T * K * max(2, ceil(P * multiplier))` slots. Size the table for the busiest rank, including padding each local expert to a multiple of 256 rows. Overflow traps. The balanced mean is not a safe upper bound for skewed routing.

`macrobatch_size` controls the computation row pool. It must be a multiple of `minibatch_size`, itself a multiple of 256. If all experts do not fit at once, the kernel packs whole experts into successive passes. A single expert's padded rows must fit. Order calls using the same workspace consistently across all ranks. Use `functional.create_workspace` when independent communication and execution buffers are required.

## Tests and benchmarks

Run the scheduler and build checks on a host with a C++17 compiler and Git:

```bash
python -m unittest tests.test_build tests.host.test_build_metadata
python tests/host/verify_backward_liveness.py --check-mutations
```

For development and tests, install the package in editable mode in the build environment so imports from the checkout resolve the compiled extension:

```bash
python -m pip install 'pytest>=9,<10'
python -m pip install --no-build-isolation --no-deps -e .
python -m pytest tests/test_jit.py
torchrun --standalone --nproc-per-node=4 -m pytest -s tests/test_warp_specialized.py
```

To compare forward/backward timings against the PyTorch/NCCL baseline, keep the shape variables identical in both runs. Run these modules from the editable checkout.

```bash
export NUM_LOCAL_TOKENS=2048 HIDDEN_DIM=2048 INTERMEDIATE_DIM=512 NUM_EXPERTS=16 TOPK=4
torchrun --standalone --nproc-per-node=4 -m benchmarks.bench_megamok
torchrun --standalone --nproc-per-node=4 -m benchmarks.bench_nccl_torch
```

The optional DeepEP comparison scripts require DeepEP and Transformer Engine. The HybridEP comparison also requires Megatron Core with its HybridEP backend. These frameworks are separate from the MegaMoK runtime.

## License and attribution

MegaMoK is distributed under the [Apache License 2.0](LICENSE). It adapts the EP scheduling framework and interfaces from [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens) and the SM100 MoE kernel design from [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM). DeepGEMM-derived portions retain the [MIT license](licenses/LICENSE.DeepGEMM). Device-side profiling adapts the [FlashInfer profiler](https://github.com/flashinfer-ai/flashinfer/blob/c802a05/include/flashinfer/profiler.cuh). The build uses [CUTLASS/CuTe](https://github.com/NVIDIA/cutlass) C++ headers under BSD-3-Clause. See [third-party notices](licenses/THIRD_PARTY.md) and [contributing](CONTRIBUTING.md).

The backward recomputation follows the token-reordered gradient formulation in [SonicMoE](https://arxiv.org/abs/2512.14080). [ThunderKittens](https://github.com/HazyResearch/ThunderKittens) provided primitives for earlier implementations. When citing the scheduling lineage, credit Stuart H. Sul, Nash Brown, Henry Wildermuth, William Lin and Federico Cassano, *Mixture-of-Kittens: MoE Megakernel for NVL72s* (2026).
