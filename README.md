# MegaMoK

MegaMoK fuses token dispatch, SwiGLU expert computation and output combine for BF16 MoE training on NVIDIA Blackwell GPUs. When a token selects several experts on the same peer GPU, that peer pulls the token once over NVLink. The backward kernel computes gradients for the inputs, router weights and expert weights.

![MegaMoK training architecture, from the expert-parallel routing schedule through the persistent forward kernel to backward gradient computation.](docs/architecture.svg)

## Build and run

Use Linux, Python 3.12+, a CUDA-enabled PyTorch 2.x build (2.10 or later), a matching CUDA 13.x toolkit, GNU Make and a C++20 compiler. MegaMoK targets B200 and B300. The command below uses eight GPUs in one NVLink domain.

```bash
git clone https://github.com/alan-hpc/megamok.git
cd megamok
python -m pip install 'setuptools>=80' wheel ninja
git clone --depth 1 --branch v4.5.1 https://github.com/NVIDIA/cutlass.git ../cutlass
export MEGAMOK_CUTLASS_DIR="$(cd ../cutlass && pwd)"
PYTHON="$(command -v python)" ./build.sh
python -m pip install --no-deps dist/megamok-*.whl

torchrun --standalone --nproc-per-node=8 examples/train_step.py
```

The wheel includes the CUTLASS headers. Keep `nvcc` available for the first run of each new layer shape. The [training example](examples/train_step.py) builds the routing schedule and runs forward, backward and one SGD update.

Forward scheduling has two independent compile-time settings. Both default to `0`.

| Setting | Behavior |
| --- | --- |
| `MEGAMOK_USE_SCHEDULER_WARP=0` | Each compute role enumerates its CTA’s static tiles. |
| `MEGAMOK_USE_SCHEDULER_WARP=1` | One warp per CTA publishes the same static tiles through a two-slot queue. |
| `MEGAMOK_USE_SCHEDULER_WARP=2` | A two-CTA cluster processes one M block through FC1 and FC2. Its scheduler warps use Blackwell CLC to acquire further M blocks. |
| `MEGAMOK_USE_ELASTIC_SM=1` | One CTA per rank exchanges the entry and exit signals. Each rank can run with a different number of resident clusters. |

Set the flags before `torchrun`, for example:

```bash
export MEGAMOK_EXTRA_DEFINES='-DMEGAMOK_USE_SCHEDULER_WARP=2 -DMEGAMOK_USE_ELASTIC_SM=1'
torchrun --standalone --nproc-per-node=8 examples/train_step.py
```

Mode 2 or elastic scheduling separates Dispatch, compute and Combine into stream-ordered launches. All EP ranks must participate in the same order, and each rank needs resources for a two-CTA compute cluster. The fixed-grid profiler supports the fused forward path (modes 0 and 1 with elastic scheduling off).

## Validation

On **8× B300**, the BF16 reference comparison gave **0.371% relative L1 error** for the output and **at most 0.426%** across eight gradients. Each rank processed 512 tokens with hidden size 2048, expert width 512 and top-2 routing over 16 experts. [Tested commit](https://github.com/alan-hpc/megamok/commit/c3eecfa1e82fa538e2bc22fa34bc6bb55d291d06) · [Tests](tests/) · [Benchmarks](benchmarks/)

## License

[Apache-2.0](LICENSE). MegaMoK builds on [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens) and [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM). See [third-party notices and credits](licenses/THIRD_PARTY.md).
