// PyTorch binding for the single warp-specialized backward specialization in moe_backward.cu.
#include <vector>

#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "moe_backward_args.h"

extern "C" int  moe_backward_smem_bytes();
extern "C" void moe_backward_layout(int64_t* out);
extern "C" int  moe_backward_launch(const void* args, const int64_t* sym_ptrs, int rank_idx, void* stream);

static std::vector<int64_t> layout()
{
    int64_t out[7];
    moe_backward_layout(out);
    return std::vector<int64_t>(out, out + 7);
}

template<typename T = void>
static T* ptr(const torch::Tensor& t, torch::ScalarType dtype, const char* name)
{
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dtype, "warp-specialized backward: ", name, " must be a contiguous CUDA tensor of dtype ", dtype);
    return reinterpret_cast<T*>(t.data_ptr());
}

// tensors: d_x, peer_rank, peer_token_idx, tokens_per_expert, num_rows, uniq_peer_rank, uniq_peer_token,
// uniq_rows, comb_meta, pad_rows, dedup_meta, row_weights, gate, up, x_routed, dy, dg, du, hp, ds_parts, dx,
// d_w1, d_w2, counters ([dy_arrival | b1_done | b2_done | x_arrival | r_done] x num_passes x num_counter_blocks,
// then pass_done [num_passes]), w1, w2
// shared (optional): x [T, H], gate_shared [T, I], up_shared [T, I], d_shared_w1 [2I, H] FP32, d_shared_w2 [H, I]
// FP32, shared_w1 [2I, H], shared_w2 [H, I]
// w1_ptrs / w2_ptrs (optional): per-expert weight addresses; d_w_ptrs (optional): device int64 [2, E] of
// per-expert FP32 gradient buffers (row 0: dW1, row 1: dW2)
static void launch(std::vector<torch::Tensor> t, std::vector<int64_t> sym_ptrs, int64_t rank_idx, int64_t num_tokens, c10::optional<std::vector<torch::Tensor>> shared, c10::optional<std::vector<int64_t>> w1_ptrs, c10::optional<std::vector<int64_t>> w2_ptrs, c10::optional<torch::Tensor> d_w_ptrs, bool deferred_combine, bool allow_multi_pass, int64_t num_passes, bool pull_x)
{
    TORCH_CHECK(t.size() == 26, "warp-specialized backward: expected 26 tensors");
    TORCH_CHECK(rank_idx >= 0 && rank_idx < static_cast<int64_t>(sym_ptrs.size()),
                "warp-specialized backward: rank out of range");
    const auto               i32 = torch::kInt32, bf16 = torch::kBFloat16, f32 = torch::kFloat32;
    megamok::launch::BwdArgs a{};
    a.d_x                  = ptr(t[0], bf16, "d_x");
    a.num_tokens           = static_cast<uint32_t>(num_tokens);
    a.dbg                  = nullptr;
    a.peer_rank            = ptr<const int>(t[1], i32, "peer_rank");
    a.peer_token_idx       = ptr<const int>(t[2], i32, "peer_token_idx");
    a.tokens_per_expert    = ptr<const int>(t[3], i32, "tokens_per_expert");
    a.num_rows             = ptr<const int>(t[4], i32, "num_rows");
    a.uniq_peer_rank       = ptr<const int>(t[5], i32, "uniq_peer_rank");
    a.uniq_peer_token      = ptr<const int>(t[6], i32, "uniq_peer_token");
    a.uniq_rows            = ptr<const int>(t[7], i32, "uniq_rows");
    a.comb_meta            = ptr<const int>(t[8], i32, "comb_meta");
    a.pad_rows             = ptr<const int>(t[9], i32, "pad_rows");
    a.dedup_meta           = ptr<const int>(t[10], i32, "dedup_meta");
    a.row_weights          = ptr<float>(t[11], f32, "row_weights");
    a.gate                 = ptr(t[12], bf16, "gate_routed");
    a.up                   = ptr(t[13], bf16, "up_routed");
    a.x_routed             = ptr(t[14], bf16, "x_routed");
    a.dy                   = ptr(t[15], bf16, "dy");
    a.dg                   = ptr(t[16], bf16, "dg");
    a.du                   = ptr(t[17], bf16, "du");
    a.hp                   = ptr(t[18], bf16, "h'");
    a.ds_parts             = ptr<float>(t[19], f32, "ds_parts");
    a.dx                   = ptr(t[20], bf16, "dx");
    a.d_w1                 = ptr<float>(t[21], f32, "d_w1");
    a.d_w2                 = ptr<float>(t[22], f32, "d_w2");
    const auto    counters = ptr<uint32_t>(t[23], i32, "counters");
    const int64_t per_kind = (t[23].numel() - num_passes) / 5;   // num_passes x counter blocks
    TORCH_CHECK(num_passes > 0 && 5 * per_kind + num_passes == t[23].numel(), "warp-specialized backward: counters size");
    a.dy_arrival = counters, a.b1_done = counters + per_kind, a.b2_done = counters + 2 * per_kind;
    a.x_arrival = counters + 3 * per_kind, a.r_done = counters + 4 * per_kind, a.pass_done = counters + 5 * per_kind;
    a.allow_multi_pass = allow_multi_pass ? 1u : 0u;
    a.pull_x           = pull_x ? 1u : 0u;
    a.deferred_combine = deferred_combine ? 1u : 0u;
    a.w1               = ptr(t[24], bf16, "w1");
    a.w2               = ptr(t[25], bf16, "w2");
    a.num_shared_rows  = 0;
    a.gate_shared = a.up_shared = a.x_local = nullptr;
    a.d_shared_w1 = a.d_shared_w2 = nullptr;
    a.shared_w1 = a.shared_w2 = nullptr;
    TORCH_CHECK(w1_ptrs.has_value() == w2_ptrs.has_value(), "warp-specialized backward: give both w1_ptrs and w2_ptrs");
    a.w1_ptrs   = w1_ptrs.has_value() ? w1_ptrs->data() : nullptr;
    a.w2_ptrs   = w2_ptrs.has_value() ? w2_ptrs->data() : nullptr;
    a.d_w1_ptrs = a.d_w2_ptrs = nullptr;
    if (d_w_ptrs.has_value())
    {
        TORCH_CHECK(d_w_ptrs->is_cuda() && d_w_ptrs->scalar_type() == torch::kInt64 && d_w_ptrs->dim() == 2 &&
                        d_w_ptrs->size(0) == 2 && d_w_ptrs->is_contiguous(),
                    "warp-specialized backward: d_w_ptrs must be CUDA int64 [2, E]");
        auto base   = reinterpret_cast<float* const*>(d_w_ptrs->data_ptr());
        a.d_w1_ptrs = base;
        a.d_w2_ptrs = base + d_w_ptrs->size(1);
    }
    if (shared.has_value())
    {
        const auto& sh = *shared;
        TORCH_CHECK(sh.size() == 7, "warp-specialized backward: shared = (x, gate, up, d_w1, d_w2, w1, w2)");
        a.x_local         = ptr(sh[0], bf16, "x");
        a.gate_shared     = ptr(sh[1], bf16, "gate_shared");
        a.up_shared       = ptr(sh[2], bf16, "up_shared");
        a.d_shared_w1     = ptr<float>(sh[3], f32, "d_shared_w1");
        a.d_shared_w2     = ptr<float>(sh[4], f32, "d_shared_w2");
        a.shared_w1       = ptr(sh[5], bf16, "shared_w1");
        a.shared_w2       = ptr(sh[6], bf16, "shared_w2");
        a.num_shared_rows = static_cast<uint32_t>(num_tokens);
    }
    auto      stream = at::cuda::getCurrentCUDAStream();
    const int rc     = moe_backward_launch(&a, sym_ptrs.data(), static_cast<int>(rank_idx), stream.stream());
    TORCH_CHECK(rc == 0, "warp-specialized backward launch failed: ", cudaGetErrorString(static_cast<cudaError_t>(rc)));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("smem_bytes", &moe_backward_smem_bytes, "Dynamic shared memory bytes of the kernel");
    m.def("layout", &layout, "Symmetric-buffer byte offsets");
    m.def("launch", &launch, "Launch the warp-specialized backward on the current stream");
}
