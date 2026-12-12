# MegaMoK

Inspired by DeepSeek’s MegaMoE, Mixture-of-Kittens (MoK) and SonicMoE, MegaMoK brings a BF16 MoE training megakernel to Megatron-LM through its existing MoK backend. On NVIDIA Blackwell, the default forward kernel fuses token dispatch, SwiGLU expert computation and output combine. Each peer GPU pulls a token once over NVLink even when several of its experts need it. Backward computes gradients for tokens, router weights and expert weights.

![MegaMoK expert-parallel training architecture](docs/architecture.svg)

## Build and install

- **Software**
  - Linux, Python 3.12+ with development headers, and CUDA-enabled PyTorch 2.10 or later in the 2.x series.
  - CUDA 13.x toolkit matching PyTorch’s CUDA major and minor version, GNU Make and a C++20 compiler.
- **Hardware**
  - NVIDIA B200 (SM100) or B300 (SM103).
  - For the EP8 example, eight GPUs in one NVLink domain.

```bash
git clone --recurse-submodules https://github.com/alan-hpc/megamok.git
cd megamok
python -m pip install 'setuptools>=80' wheel ninja
PYTHON=python ./build.sh
python -m pip install --no-deps dist/megamok-*.whl
```

- **Source checkout** — The clone includes CUTLASS v4.5.1 in `3rdparty/cutlass`. For an existing checkout, run `git submodule update --init 3rdparty/cutlass`.
- **Installed wheel** — CUTLASS and CuTe headers are bundled. Keep `nvcc` on `PATH` for the first run of each new layer shape.

## Usage

### Use the existing MoK backend in Megatron-LM

1. In a Megatron environment with a BF16 MoK integration, replace the distribution that provides `mok`. Run these commands from the MegaMoK checkout after building the wheel.

   ```bash
   python -m pip uninstall -y mixture-of-kittens
   python -m pip install --force-reinstall --no-deps dist/megamok-*.whl
   ```

2. Verify the backend in the Python environment used by the training launcher.

   ```bash
   python -c "import mok; from mok import functional; assert mok.__implementation__ == 'megamok'; print(mok.__file__)"
   ```

3. Launch your existing BF16 training job with its MoK backend selected. For integrations exposing `TransformerConfig.moe_megakernel_backend`, use `moe_megakernel_backend="mok"`. The wheel supplies `mok.functional.MoKConfig`, `build_schedule`, `forward` and `backward` under the original imports. Legacy communication-SM settings are accepted for compatibility. MegaMoK’s forward scheduling options are listed below.

### Run one training step on eight GPUs

```bash
torchrun --standalone --nproc-per-node=8 examples/train_step.py
```

- **Routing** — Build the expert-parallel schedule for top-2 routing.
- **Training** — Run forward and backward, sum shared-expert gradients across ranks, then apply one SGD update. [Training example](examples/train_step.py)

## Forward scheduling

- **Tile assignment** — `MEGAMOK_USE_SCHEDULER_WARP`
  - `0` (default) — Each compute role enumerates its CTA’s static tiles.
  - `1` — A dedicated warp per CTA publishes the same tiles through a two-slot queue.
  - `2` — A two-CTA cluster completes FC1 and FC2 for one M block. Its scheduler warps use Blackwell Cluster Launch Control (CLC) to acquire additional M blocks.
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

- **BF16 reference on 8 × B300 (EP8)** — [Tested revision](https://github.com/alan-hpc/megamok/commit/c3eecfa1e82fa538e2bc22fa34bc6bb55d291d06)
  - **Workload** — 512 tokens per rank, hidden size 2,048, expert width 512, top-2 routing over 16 experts.
  - **Relative L1 error** — 0.371% for the output and at most 0.426% across eight gradients.
- **Forward scheduling on 8 × B300 (EP8)** — [Tested revision](https://github.com/alan-hpc/megamok/commit/c6550ecb014aa79e88c86299922e8cb5fc03f654)
  - **Equivalence** — All six switch combinations produced bitwise-identical outputs and gradients across nine workloads. Maximum relative L1 error against the BF16 reference was 0.440%.
  - **Partial SM availability** — All three elastic modes completed forward with 4 to 18 SMs per GPU occupied by a separate workload.

[Tests](tests/) · [Benchmarks](benchmarks/)

## License

[Apache-2.0](LICENSE). MegaMoK builds on [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens) and [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM). See [third-party notices and credits](licenses/THIRD_PARTY.md).
