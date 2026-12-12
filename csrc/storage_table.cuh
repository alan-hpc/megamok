#pragma once

// Device pointer tables for per-expert (split) routed weights and their gradients.
// The JIT launchers build their own TMA descriptors; only each expert's address is needed here.

#include <ATen/ops/empty.h>
#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <vector>

namespace megamok::storage_table {

class ScopedCudaPrimaryContext final
{
public:
    explicit ScopedCudaPrimaryContext(int device_index)
    {
        TORCH_CHECK(cuDeviceGet(&device_, device_index) == CUDA_SUCCESS,
                    "MegaMoK cuDeviceGet failed");
        CUcontext context = nullptr;
        TORCH_CHECK(cuDevicePrimaryCtxRetain(&context, device_) == CUDA_SUCCESS,
                    "MegaMoK cuDevicePrimaryCtxRetain failed");
        const CUresult result = cuCtxPushCurrent(context);
        if (result != CUDA_SUCCESS)
        {
            (void)cuDevicePrimaryCtxRelease(device_);
        }
        TORCH_CHECK(result == CUDA_SUCCESS, "MegaMoK cuCtxPushCurrent failed");
    }

    ~ScopedCudaPrimaryContext() noexcept
    {
        CUcontext context = nullptr;
        (void)cuCtxPopCurrent(&context);
        (void)cuDevicePrimaryCtxRelease(device_);
    }

    ScopedCudaPrimaryContext(const ScopedCudaPrimaryContext&)            = delete;
    ScopedCudaPrimaryContext& operator=(const ScopedCudaPrimaryContext&) = delete;

private:
    CUdevice device_ = 0;
};

static __host__ inline at::Tensor make_expert_storage_table(
    const std::vector<at::Tensor>& expert_tensors)
{
    TORCH_CHECK(!expert_tensors.empty(), "MegaMoK expert tensor list must not be empty");
    TORCH_CHECK(expert_tensors.front().is_cuda(), "MegaMoK expert tensors must be on CUDA");
    const auto device = expert_tensors.front().device();
    // Preserve the calling thread's Driver context, including on fresh autograd workers.
    ScopedCudaPrimaryContext context_guard(device.index());
    std::vector<uint64_t>    pointers;
    pointers.reserve(expert_tensors.size());
    for (const auto& tensor : expert_tensors)
    {
        TORCH_CHECK(tensor.device() == device,
                    "MegaMoK expert tensors must all be on the same CUDA device");
        TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() && tensor.dim() == 2,
                    "MegaMoK expert tensors must be contiguous CUDA matrices");
        TORCH_CHECK(tensor.scalar_type() == expert_tensors.front().scalar_type(),
                    "MegaMoK expert tensors must all have the same dtype");
        pointers.emplace_back(reinterpret_cast<uint64_t>(tensor.data_ptr()));
    }

    const int64_t bytes = static_cast<int64_t>(pointers.size() * sizeof(uint64_t));
    auto          host  = at::empty(
        {bytes},
        at::TensorOptions().device(at::kCPU).dtype(at::kByte).pinned_memory(true));
    std::memcpy(host.data_ptr(), pointers.data(), static_cast<size_t>(bytes));
    auto table = at::empty(
        {bytes},
        at::TensorOptions().device(device).dtype(at::kByte));
    table.copy_(host, /*non_blocking=*/true);
    return table;
}

// Routed weights are always BF16.
static __host__ inline at::Tensor make_routed_weight_storage_table_bf16(
    const std::vector<at::Tensor>& expert_tensors)
{
    TORCH_CHECK(!expert_tensors.empty() && expert_tensors.front().scalar_type() == at::kBFloat16,
                "MegaMoK routed weights must have dtype bfloat16");
    return make_expert_storage_table(expert_tensors);
}

// Main grads are FP32 (fused accumulation) or BF16.
static __host__ inline at::Tensor make_routed_d_weight_storage_table(
    const std::vector<at::Tensor>& expert_tensors)
{
    TORCH_CHECK(!expert_tensors.empty(), "MegaMoK expert gradient list must not be empty");
    const auto dtype = expert_tensors.front().scalar_type();
    TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kFloat,
                "MegaMoK split main grads must have dtype bfloat16 or float32");
    return make_expert_storage_table(expert_tensors);
}

}   // namespace megamok::storage_table
