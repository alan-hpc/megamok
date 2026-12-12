// Adapted and modified for MegaMoK from Mixture-of-Kittens (Apache-2.0).
#include <torch/extension.h>

#include "profile.cuh"
#include "scheduler.cuh"
#include "storage_table.cuh"
#include "utils.cuh"

// Install (or clear, with an empty tensor) the global task-timeline buffer of the -DMEGAMOK_PROFILE build.
static void set_profile_buffer(const at::Tensor& buffer)
{
#ifdef MEGAMOK_PROFILE
    TORCH_CHECK(buffer.numel() == 0 || (buffer.is_cuda() && buffer.scalar_type() == at::kInt && buffer.is_contiguous()),
                "profile buffer must be a contiguous CUDA int32 tensor");
    uint32_t* ptr = buffer.numel() ? reinterpret_cast<uint32_t*>(buffer.data_ptr()) : nullptr;
    TORCH_CHECK(cudaMemcpyToSymbol(megamok_prof::g_buffer, &ptr, sizeof(ptr)) == cudaSuccess, "cudaMemcpyToSymbol failed");
#else
    (void)buffer;
    TORCH_CHECK(false, "megamok._C was built without -DMEGAMOK_PROFILE");
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("set_profile_buffer", &set_profile_buffer, "Install the MEGAMOK_PROFILE task-timeline buffer");
    m.def("all_gather_top_experts", &utils::all_gather_top_experts::all_gather_top_experts_entrypoint, "", pybind11::arg("top_experts"), pybind11::arg("all_gather_top_experts_buffer"), pybind11::arg("all_gather_top_experts_buffer_multicast_ptr"), pybind11::arg("rank"), pybind11::arg("chunk_bytes"));
    m.def("barrier_all", &utils::barrier_all::barrier_all_entrypoint, "", pybind11::arg("barrier_buffer"), pybind11::arg("barrier_buffer_ptrs"), pybind11::arg("barrier_buffer_multicast_ptr"), pybind11::arg("target"));
    m.def("schedule", &scheduler::schedule_entrypoint, "", pybind11::arg("topk_all"), pybind11::arg("num_local_experts"), pybind11::arg("schedule_capacity"), pybind11::arg("rank"), pybind11::arg("legacy") = false);
    m.def("dedup_schedule", &scheduler::dedup::dedup_schedule_entrypoint, "", pybind11::arg("schedule_peer_rank"), pybind11::arg("schedule_peer_token_idx"), pybind11::arg("num_tokens"), pybind11::arg("world_size"), pybind11::arg("num_local_tokens"), pybind11::arg("topk"), pybind11::arg("num_local_experts"), pybind11::arg("minibatch_size"));
    m.def("make_routed_weight_storage_table_bf16",
          &megamok::storage_table::make_routed_weight_storage_table_bf16,
          "",
          pybind11::arg("expert_tensors"));
    m.def("make_routed_d_weight_storage_table",
          &megamok::storage_table::make_routed_d_weight_storage_table,
          "",
          pybind11::arg("expert_tensors"));
}
