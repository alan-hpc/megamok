# MegaMoK

MegaMoK is a BF16 MoE training megakernel for NVIDIA Blackwell GPUs, inspired by [DeepSeek’s MegaMoE](https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh), [Mixture-of-Kittens (MoK)](https://github.com/cursor/mixture-of-kittens) and [SonicMoE](https://github.com/Dao-AILab/sonic-moe). [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) installations that already use MoK can switch to MegaMoK through the same Python interface.

![Warp roles in the default 16-warp MegaMoK forward CTA on B300](docs/forward-warps.svg)

- **Forward** — Fuse token dispatch, SwiGLU expert computation and output combine in the default kernel. A peer pulls each token once over NVLink, even if several local experts need it.
- **Backward** — Compute gradients for the input tokens, router weights and expert weights.

## Quick start

### 1. Check the environment

- **Software**
  - Linux
  - Python 3.12+ with development headers
  - CUDA-enabled PyTorch >=2.10, <3
  - CUDA 13.x toolkit matching PyTorch’s CUDA major and minor version
  - GNU Make
  - C++20 compiler
- **Hardware**
  - NVIDIA B200 (SM100) or B300 (SM103).
  - For the EP8 example, eight GPUs in one NVLink domain.

### 2. Build the wheel

```bash
git clone --recurse-submodules https://github.com/alan-hpc/megamok.git
cd megamok
python -m pip install 'setuptools>=80' wheel ninja
PYTHON=python ./build.sh
```

The recursive clone pins CUTLASS v4.5.1 in `3rdparty/cutlass`. To initialize it in an existing checkout, run `git submodule update --init 3rdparty/cutlass`.

### 3. Install in the training environment

- **Replacing MoK** — First run `python -m pip uninstall -y mixture-of-kittens` in the environment used by your Megatron launcher. Both distributions provide the `mok` package.
- **Install the wheel** — From the MegaMoK checkout, run:

  ```bash
  python -m pip install --force-reinstall --no-deps dist/megamok-*.whl
  ```

- **First run** — The wheel includes CUTLASS and CuTe headers. Keep `nvcc` available to compile kernels for each new layer shape.

## Usage

### Megatron-LM with an existing MoK backend

1. **Select MoK.** Keep `--moe-megakernel-backend mok` in your training command, or set `moe_megakernel_backend: mok` in YAML. The BF16 adapter uses grouped SwiGLU experts, a shared expert of the same width, fused gradient accumulation, and TP = expert TP = 1.
2. **Check which package the launcher will load.** Run this from the Megatron checkout, in the training environment:

   ```bash
   python -c "import mok; assert mok.__implementation__ == 'megamok'; print(mok.__file__)"
   ```

3. **Launch your training job** with its usual command. The adapter continues to call `mok.functional.MoKConfig`, `build_schedule`, `forward` and `backward`. MegaMoK accepts legacy communication-SM settings and uses the forward scheduling controls below.

### Standalone EP8 training step

From the MegaMoK checkout:

```bash
torchrun --standalone --nproc-per-node=8 examples/train_step.py
```

- **Route** — Build a top-2 schedule across eight ranks.
- **Train** — Run forward and backward, sum shared-expert gradients across ranks, then apply one SGD update. [Training example](examples/train_step.py)

## Forward scheduling

- **GEMM tile assignment** — `MEGAMOK_USE_SCHEDULER_WARP`
  - `0` (default) — **Static persistent kernel scheduler.** Each compute role independently enumerates the same tiles for its CTA. With 148 CTAs, CTA 68 handles tiles 68, 216, 364, and so on.
  - `1` — **Static persistent kernel scheduler with a dedicated warp.** Warp 7 in each CTA enumerates the same fixed tile sequence and publishes descriptors through a two-slot queue. The TMA, MMA and epilogue warps read their work from that queue.
  - `2` — **Dynamic persistent kernel scheduler with a dedicated warp.** The leader CTA’s scheduler warp uses Blackwell Cluster Launch Control (CLC) to claim additional M blocks for its two-CTA cluster. For each M block, the two scheduler warps publish even and odd N tiles to their respective CTA queues, first for FC1 and then for FC2.
- **Cross-rank synchronization** — `MEGAMOK_USE_ELASTIC_SM`
  - `0` (default) — The configured CTA grid participates in the rank gate.
  - `1` — One CTA per rank exchanges entry and exit signals. Ranks can have different numbers of resident compute clusters.

Set the flags before launching all EP ranks. For example, to use CLC with elastic synchronization:

```bash
MEGAMOK_EXTRA_DEFINES='-DMEGAMOK_USE_SCHEDULER_WARP=2 -DMEGAMOK_USE_ELASTIC_SM=1' \
  torchrun --standalone --nproc-per-node=8 examples/train_step.py
```

- **Execution** — CLC or elastic synchronization splits dispatch, compute and combine into stream-ordered launches. Every rank must enter the collectives in the same order and have capacity for a two-CTA compute cluster.
- **Profiling** — The fixed-grid profiler supports the fused forward path (scheduler mode `0` or `1` with elastic synchronization off).

## Validation

- **Installation and Megatron integration on 8 × B300** — [Tested wheel revision](https://github.com/alan-hpc/megamok/commit/865ef794a77ea5bef9e373585305aa581bf8def8)
  - **Wheel** — Built for SM103 with the pinned submodule. After installation outside the source tree, the native and MoK-compatible EP8 examples completed one SGD step with identical loss.
  - **Megatron Core** — One BF16 MoE layer ran forward and autograd backward through the existing MoK adapter. All eight ranks produced finite input gradients and nonzero router, routed-expert and shared-expert weight gradients.
- **BF16 reference on 8 × B300 (EP8)** — [Tested revision](https://github.com/alan-hpc/megamok/commit/c3eecfa1e82fa538e2bc22fa34bc6bb55d291d06)
  - **Workload** — 512 tokens per rank, hidden size 2,048, expert width 512, top-2 routing over 16 experts.
  - **Relative L1 error** — 0.371% for the output and at most 0.426% across eight gradients.
- **Forward scheduling on 8 × B300 (EP8)** — [Tested revision](https://github.com/alan-hpc/megamok/commit/c6550ecb014aa79e88c86299922e8cb5fc03f654)
  - **Equivalence** — All six switch combinations produced bitwise-identical outputs and gradients across nine workloads. Maximum relative L1 error against the BF16 reference was 0.440%.
  - **Partial SM availability** — All three elastic modes completed forward with 4 to 18 SMs per GPU occupied by a separate workload.

[Tests](tests/) · [Benchmarks](benchmarks/)

## License

[Apache-2.0](LICENSE). MegaMoK builds on [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens) and [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM). See [third-party notices and credits](licenses/THIRD_PARTY.md).
