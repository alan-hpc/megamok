// PyTorch binding for the single warp-specialized forward specialization in moe_forward.cu.
#include <vector>

#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

extern "C" int  moe_forward_smem_bytes();
extern "C" int  moe_forward_block_m();
extern "C" void moe_forward_layout(int64_t* out);
extern "C" int  moe_forward_launch(void* y, const int64_t* sym_ptrs, int rank_idx, const int* peer_rank, const int* peer_token_idx, const int* tokens_per_expert, const int* num_rows, float* row_weights, uint32_t* l1_arrival, uint64_t* l2_arrival, void* x_routed, void* hidden, void* gate, void* up, void* w1, void* w2, const int* uniq_peer_rank, const int* uniq_peer_token, const int* uniq_rows, const int* comb_meta, const int* pad_rows, const int* dedup_meta, uint32_t* l2_done, void* y_rows, int deferred_combine, int allow_multi_pass, uint32_t* pass_done, int num_tokens, int num_shared_rows, void* shared_w1, void* shared_w2, void* shared_hidden, const int64_t* w1_ptrs, const int64_t* w2_ptrs, void* stream, void* dbg);

static std::vector<int64_t> layout()
{
    int64_t out[5];
    moe_forward_layout(out);
    return std::vector<int64_t>(out, out + 5);
}

static void check(const torch::Tensor& t, torch::ScalarType dtype, const char* name)
{
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dtype, "warp-specialized forward: ", name, " must be a contiguous CUDA tensor of dtype ", dtype);
}

static void launch(torch::Tensor y, std::vector<int64_t> sym_ptrs, int64_t rank_idx, torch::Tensor peer_rank, torch::Tensor peer_token_idx, torch::Tensor tokens_per_expert, torch::Tensor num_rows, torch::Tensor row_weights, torch::Tensor l1_arrival, torch::Tensor l2_arrival, torch::Tensor x_routed, torch::Tensor hidden, torch::Tensor gate, torch::Tensor up, torch::Tensor w1, torch::Tensor w2, c10::optional<std::vector<torch::Tensor>> dedup, c10::optional<torch::Tensor> l2_done, c10::optional<torch::Tensor> y_rows, bool deferred_combine, bool allow_multi_pass, torch::Tensor pass_done, int64_t num_tokens, c10::optional<std::vector<torch::Tensor>> shared, c10::optional<std::vector<int64_t>> w1_ptrs, c10::optional<std::vector<int64_t>> w2_ptrs, torch::Tensor dbg)
{
    // Per-expert weights: their device addresses (w1 / w2 are then only representative tensors)
    TORCH_CHECK(w1_ptrs.has_value() == w2_ptrs.has_value(), "warp-specialized forward: give both w1_ptrs and w2_ptrs");
    // shared = (w1 [2I, H], w2 [H, I], hidden [T_max, I]): the shared expert runs in the kernel
    void*   sh[3]           = {nullptr, nullptr, nullptr};
    int64_t num_shared_rows = 0;
    if (shared.has_value())
    {
        TORCH_CHECK(shared->size() == 3, "warp-specialized forward: shared = (w1, w2, hidden)");
        for (int i = 0; i < 3; ++i)
        {
            check((*shared)[i], torch::kBFloat16, "shared expert tensor");
            sh[i] = (*shared)[i].data_ptr();
        }
        num_shared_rows = num_tokens;
    }
    check(y, torch::kBFloat16, "y");
    check(peer_rank, torch::kInt32, "schedule_peer_rank");
    check(peer_token_idx, torch::kInt32, "schedule_peer_token_idx");
    check(tokens_per_expert, torch::kInt32, "tokens_per_expert");
    check(num_rows, torch::kInt32, "num_rows");
    check(row_weights, torch::kFloat32, "row_weights");
    check(l1_arrival, torch::kInt32, "l1_arrival");
    check(l2_arrival, torch::kInt64, "l2_arrival");
    check(pass_done, torch::kInt32, "pass_done");
    check(x_routed, torch::kBFloat16, "x_routed");
    check(hidden, torch::kBFloat16, "hidden");
    check(gate, torch::kBFloat16, "gate");
    check(up, torch::kBFloat16, "up");
    check(w1, torch::kBFloat16, "w1");
    check(w2, torch::kBFloat16, "w2");
    TORCH_CHECK(rank_idx >= 0 && rank_idx < static_cast<int64_t>(sym_ptrs.size()),
                "warp-specialized forward: rank out of range");
    // dedup = dedup_schedule outputs (uniq_peer_rank, uniq_peer_token, uniq_rows, comb_meta, pad_rows, meta)
    const int* dd[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    if (dedup.has_value())
    {
        TORCH_CHECK(dedup->size() == 6, "warp-specialized forward: dedup must hold the 6 dedup_schedule outputs");
        for (int i = 0; i < 6; ++i)
        {
            check((*dedup)[i], torch::kInt32, "dedup metadata");
            dd[i] = (*dedup)[i].data_ptr<int>();
        }
    }
    TORCH_CHECK(l2_done.has_value() == y_rows.has_value(),
                "warp-specialized forward: the pre-reduced combine needs both l2_done and y_rows");
    TORCH_CHECK(!deferred_combine || y_rows.has_value(),
                "warp-specialized forward: the deferred combine needs l2_done and y_rows");
    TORCH_CHECK(!y_rows.has_value() || deferred_combine || dedup.has_value(),
                "warp-specialized forward: the pre-reduced combine needs the dedup metadata");
    if (y_rows.has_value())
    {
        check(*l2_done, torch::kInt32, "l2_done");
        check(*y_rows, torch::kBFloat16, "y_rows");
    }
    auto      stream = at::cuda::getCurrentCUDAStream();
    const int rc     = moe_forward_launch(
        y.data_ptr(),
        sym_ptrs.data(),
        static_cast<int>(rank_idx),
        peer_rank.data_ptr<int>(),
        peer_token_idx.data_ptr<int>(),
        tokens_per_expert.data_ptr<int>(),
        num_rows.data_ptr<int>(),
        row_weights.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(l1_arrival.data_ptr()),
        reinterpret_cast<uint64_t*>(l2_arrival.data_ptr()),
        x_routed.data_ptr(),
        hidden.data_ptr(),
        gate.data_ptr(),
        up.data_ptr(),
        w1.data_ptr(),
        w2.data_ptr(),
        dd[0],
        dd[1],
        dd[2],
        dd[3],
        dd[4],
        dd[5],
        y_rows.has_value() ? reinterpret_cast<uint32_t*>(l2_done->data_ptr()) : nullptr,
        y_rows.has_value() ? y_rows->data_ptr() : nullptr,
        deferred_combine ? 1 : 0,
        allow_multi_pass ? 1 : 0,
        reinterpret_cast<uint32_t*>(pass_done.data_ptr()),
        static_cast<int>(num_tokens),
        static_cast<int>(num_shared_rows),
        sh[0],
        sh[1],
        sh[2],
        w1_ptrs.has_value() ? w1_ptrs->data() : nullptr,
        w2_ptrs.has_value() ? w2_ptrs->data() : nullptr,
        stream.stream(),
        dbg.numel() ? dbg.data_ptr() : nullptr);
    TORCH_CHECK(rc == 0, "warp-specialized forward launch failed: ", cudaGetErrorString(static_cast<cudaError_t>(rc)));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("smem_bytes", &moe_forward_smem_bytes, "Dynamic shared memory bytes of the kernel");
    m.def("block_m", &moe_forward_block_m, "Pool block rows (BLOCK_M)");
    m.def("layout", &layout, "Symmetric-buffer byte offsets");
    m.def("launch", &launch, "Launch the warp-specialized forward on the current stream");
}
