#pragma once

// CUDA graph capture and concurrent stream state, only needed by ggml-cuda.cu and fusion.cu

#include "common-context.cuh"

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef USE_CUDA_GRAPH
// cudaGraphExecUpdate keeps stale kernel cluster dims (cuBLAS sm90), re-instantiate when they change
// TODO: add a test, fails on H100 (driver 590.48.01, CUDA runtime 12.9.79, cuBLAS 12.9.1.4) for F16 MUL_MAT with
//       ne01 1200 <-> 1040 (k=768, n=1024) between graph updates, see https://github.com/ggml-org/llama.cpp/pull/31284
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
#define USE_CUDA_GRAPH_CLUSTER_CHECK
#endif

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
// cluster dims of a clustered kernel node
struct ggml_cuda_graph_cluster {
    size_t   node;
    uint32_t x, y, z;

    bool operator==(const ggml_cuda_graph_cluster & other) const {
        return node == other.node && x == other.x && y == other.y && z == other.z;
    }
};
#endif
#endif // USE_CUDA_GRAPH

struct ggml_cuda_graph {
#ifdef USE_CUDA_GRAPH
    void release_hip_mixed() {
#if defined(GGML_USE_HIP)
        if (!hip_fragments.empty()) {
            if (graph == hip_fragments[0].graph) {
                graph = nullptr;
            }
            if (instance == hip_fragments[0].instance) {
                instance = nullptr;
            }
        }
        cudaError_t first_error = cudaSuccess;
        for (hip_fragment & fragment : hip_fragments) {
            if (fragment.instance != nullptr) {
                const cudaError_t status = cudaGraphExecDestroy(fragment.instance);
                fragment.instance = nullptr;
                if (status != cudaSuccess && first_error == cudaSuccess) {
                    first_error = status;
                }
            }
            if (fragment.graph != nullptr) {
                const cudaError_t status = cudaGraphDestroy(fragment.graph);
                fragment.graph = nullptr;
                if (status != cudaSuccess && first_error == cudaSuccess) {
                    first_error = status;
                }
            }
        }
        hip_fragments.clear();
        hip_replay_plan.clear();
        hip_eager_gemm_nodes = false;
        if (first_error != cudaSuccess) {
            (void) cudaGetLastError();
        }
#endif
    }

    void release() {
        enum ggml_status status = GGML_STATUS_SUCCESS;
        const auto cleanup = [&](auto && callback) {
            const enum ggml_status current = ggml_backend_noexcept_status([&]() {
                callback();
                return GGML_STATUS_SUCCESS;
            });
            status = ggml_backend_status_merge(status, current);
        };
        cleanup([&]() { release_hip_mixed(); });
        if (instance != nullptr) {
            cleanup([&]() {
                CUDA_CHECK(cudaGraphExecDestroy(instance));
                instance = nullptr;
            });
        }
        if (graph != nullptr) {
            cleanup([&]() {
                CUDA_CHECK(cudaGraphDestroy(graph));
                graph = nullptr;
            });
        }
        if (status != GGML_STATUS_SUCCESS) {
            throw ggml_backend_exception { status, 0 };
        }
    }

    ~ggml_cuda_graph() {
        ggml_backend_noexcept_void([&]() { release(); });
    }
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t instance = nullptr;
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters;
#endif
    size_t num_nodes = 0;
    std::vector<cudaGraphNode_t> nodes;
    bool disable_due_to_gpu_arch = false;
    bool warmup_complete = false;
    bool property_baseline = false;
    // HIP hipBLASLt GEMMs cannot join a capturing stream. Those nodes run
    // eagerly between capture fragments. Reuse launches the kept fragment
    // executables in order, interleaved with the same GEMMs; graph/instance
    // alias the first fragment so observation still sees one executable.
    bool hip_eager_gemm_nodes = false;
#if defined(GGML_USE_HIP)
    struct hip_fragment {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t instance = nullptr;
    };
    struct hip_replay_step {
        bool is_fragment = false;
        int index = -1;
    };
    std::vector<hip_fragment> hip_fragments;
    std::vector<hip_replay_step> hip_replay_plan;
#endif
    uint64_t uid = 0;
    uint64_t executable_generation = 0;
    uint32_t last_executable_change = GGML_BACKEND_GRAPH_EXECUTABLE_CHANGE_NONE_V1;
    int64_t last_used_time = 0;
    // Capture identity only. Do not store a full ggml_tensor: HIP/CUDA write
    // tensor->extra (and sometimes name) on every launch, which is not a
    // topology change. v0.1.36 skipped this compare on uid reuse; keying by
    // uid removed that short-circuit, so a full-tensor memcmp recaptured
    // every decode step.
    struct node_properties {
        ggml_type type;
        ggml_op   op;
        int32_t   flags;
        int32_t   op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
        int64_t   ne[GGML_MAX_DIMS];
        size_t    nb[GGML_MAX_DIMS];
        const void * buffer;
        const void * data;
        const void * view_src;
        size_t       view_offs;
        const void * extra_data;
        void *   node_src_data_ptrs[GGML_MAX_SRC];
        int64_t  node_src_ne[GGML_MAX_SRC][GGML_MAX_DIMS];
        size_t   node_src_nb[GGML_MAX_SRC][GGML_MAX_DIMS];
    };
    std::vector<node_properties> node_props;

    bool is_enabled() const {
        static const bool disable_cuda_graphs_due_to_env = (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr);
        return !(disable_due_to_gpu_arch || disable_cuda_graphs_due_to_env || ggml_cuda_pool_debug_enabled());
    }
#endif
};

struct ggml_cuda_concurrent_event {
    std::vector<cudaEvent_t> join_events;
    cudaEvent_t              fork_event = nullptr;

    int                                          n_streams = 0;
    std::unordered_map<const ggml_tensor *, int> stream_mapping;

    // Original order of nodes in this concurrent region (before interleaving)
    // Used to restore grouping for fusion within streams
    std::vector<const ggml_tensor *> original_order;

    const ggml_tensor * join_node;

    ggml_cuda_concurrent_event() = default;

    ggml_cuda_concurrent_event(const ggml_cuda_concurrent_event &) = delete;
    ggml_cuda_concurrent_event & operator=(const ggml_cuda_concurrent_event &) = delete;

    explicit ggml_cuda_concurrent_event(int n_streams) : n_streams(n_streams) {
        join_events.resize(n_streams);

        for (size_t i = 0; i < join_events.size(); ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&join_events[i], cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    }

    ggml_cuda_concurrent_event(ggml_cuda_concurrent_event && other) noexcept
    : join_events(std::move(other.join_events))
    , fork_event(other.fork_event)
    , n_streams(other.n_streams)
    , stream_mapping(std::move(other.stream_mapping))
    , original_order(std::move(other.original_order))
    , join_node(other.join_node) {
        other.fork_event = nullptr;
    }

    // 1. check if any branches write to overlapping memory ranges (except the join node)
    // 2. check whether all srcs are either within the branch or outside the nodes covered by ggml_cuda_concurrent_event
    // we assume all nodes have the same buffer
    bool is_valid() const {
        std::vector<std::vector<std::pair<int64_t, int64_t>>> write_ranges;
        write_ranges.resize(n_streams);

        // get join_node's memory range to exclude from overlap checking.
        // multiple nodes can use join_node's buffer; we synchronize on the join node.
        const ggml_tensor * join_t     = join_node->view_src ? join_node->view_src : join_node;
        const int64_t       join_start = (int64_t) join_t->data;
        const int64_t       join_end   = join_start + ggml_nbytes(join_t);

        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer.
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // concurrent streams begin from 1
            write_ranges[stream - 1].emplace_back(t_start, t_end);
        }

        for (int i = 0; i < n_streams; ++i) {
            // sorts first by start then by end of write range
            std::sort(write_ranges[i].begin(), write_ranges[i].end());
        }

        bool writes_overlap = false;
        bool dependent_srcs = false;
        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // check if this buffer's write data overlaps with another stream's
            std::pair<int64_t, int64_t> data_range = std::make_pair(t_start, t_end);
            for (int i = 0; i < n_streams; ++i) {
                if (i == stream - 1) {
                    continue;
                }
                auto it = std::lower_bound(write_ranges[i].begin(), write_ranges[i].end(), data_range);

                if (it != write_ranges[i].end()) {
                    const std::pair<int64_t, int64_t> & other = *it;

                    // std::lower_bound returns the first element where other >= data_range (lexicographically).
                    // This guarantees other.first >= data_range.first.
                    // Therefore, overlap occurs iff other.first < data_range.second
                    // (i.e., the other range starts before this range ends).
                    if (other.first < data_range.second) {
                        GGML_LOG_DEBUG("Writes overlap for %s", tensor->name);
                        writes_overlap = true;
                        break;
                    }
                }
            }

            //check if all srcs are either in branch or don't have a branch
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (!tensor->src[i]) {
                    continue;
                }

                auto it = stream_mapping.find(tensor->src[i]);

                if (it == stream_mapping.end()) {
                    continue;
                }

                if (it->second != stream) {
                    dependent_srcs = true;
                    break;
                }
            }

            if (dependent_srcs || writes_overlap) {
                break;
            }
        }

        return !writes_overlap && !dependent_srcs;
    }

    void release() {
        enum ggml_status status = GGML_STATUS_SUCCESS;
        const auto cleanup = [&](auto && callback) {
            const enum ggml_status current = ggml_backend_noexcept_status([&]() {
                callback();
                return GGML_STATUS_SUCCESS;
            });
            status = ggml_backend_status_merge(status, current);
        };
        if (fork_event != nullptr) {
            cleanup([&]() {
                CUDA_CHECK(cudaEventDestroy(fork_event));
                fork_event = nullptr;
            });
        }
        for (cudaEvent_t & event : join_events) {
            if (event != nullptr) {
                cleanup([&]() {
                    CUDA_CHECK(cudaEventDestroy(event));
                    event = nullptr;
                });
            }
        }
        if (status != GGML_STATUS_SUCCESS) {
            throw ggml_backend_exception { status, 0 };
        }
    }

    ~ggml_cuda_concurrent_event() {
        ggml_backend_noexcept_void([&]() { release(); });
    }
};

struct ggml_cuda_stream_context {
    std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> concurrent_events;

    void reset() {
        enum ggml_status status = GGML_STATUS_SUCCESS;
        for (auto it = concurrent_events.begin(); it != concurrent_events.end();) {
            const enum ggml_status current = ggml_backend_noexcept_status([&]() {
                it->second.release();
                return GGML_STATUS_SUCCESS;
            });
            status = ggml_backend_status_merge(status, current);
            if (current == GGML_STATUS_SUCCESS) {
                it = concurrent_events.erase(it);
            } else {
                ++it;
            }
        }
        if (status != GGML_STATUS_SUCCESS) {
            throw ggml_backend_exception { status, 0 };
        }
    }
};
