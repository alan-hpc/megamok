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

To run forward with a dedicated scheduling warp in each CTA, set `MEGAMOK_EXTRA_DEFINES=-DMEGAMOK_USE_SCHEDULER_WARP=1` before starting `torchrun`. The default is `0`. Both modes use the same static tile assignment.

## Validation

On **8× B300**, the BF16 reference comparison gave **0.371% relative L1 error** for the output and **at most 0.426%** across eight gradients. Each rank processed 512 tokens with hidden size 2048, expert width 512 and top-2 routing over 16 experts. [Tested commit](https://github.com/alan-hpc/megamok/commit/c3eecfa1e82fa538e2bc22fa34bc6bb55d291d06) · [Tests](tests/) · [Benchmarks](benchmarks/)

## License

[Apache-2.0](LICENSE). MegaMoK builds on [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens) and [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM). See [third-party notices and credits](licenses/THIRD_PARTY.md).
