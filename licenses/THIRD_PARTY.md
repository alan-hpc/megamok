# Third-party notices

| Component | Scope | Terms |
|---|---|---|
| [Mixture-of-Kittens](https://github.com/cursor/mixture-of-kittens) | Receiver-side EP scheduling, bindings, Python interfaces, benchmarks and test infrastructure adapted for MegaMoK's BF16 kernel. | Copyright 2026 Cursor Research. [Apache-2.0](../LICENSE). |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | SM100 MoE implementation, memory layouts, TMA/MMA and PTX utilities adapted for BF16 training. | Copyright (c) 2025 DeepSeek. [MIT](LICENSE.DeepGEMM). |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/c802a05/include/flashinfer/profiler.cuh) | Device event recording in the profiling headers. MegaMoK uses warp-role tracks and explicit event cursors. | Copyright (c) 2025 by FlashInfer team. Apache-2.0. [Upstream notice](NOTICE.FlashInfer). |
| [CUTLASS/CuTe](https://github.com/NVIDIA/cutlass) | The source checkout pins v4.5.1 in `3rdparty/cutlass`. The wheel bundles the selected CUTLASS and CuTe headers with their license in `megamok/include/LICENSE.CUTLASS`. | BSD-3-Clause. See the license accompanying the headers in each built wheel. |

The backward recomputation follows the token-reordered gradient formulation in [SonicMoE](https://arxiv.org/abs/2512.14080). [ThunderKittens](https://github.com/HazyResearch/ThunderKittens) provided primitives for earlier implementations. The upstream scheduling reference is *Mixture-of-Kittens: MoE Megakernel for NVL72s* (2026) by Stuart H. Sul, Nash Brown, Henry Wildermuth, William Lin and Federico Cassano.
