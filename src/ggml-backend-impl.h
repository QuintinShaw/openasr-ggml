#pragma once

// ggml-backend internal header

#include "ggml-backend.h"

#ifdef __cplusplus
#include <new>

// Typed native failure used only inside C++ backend implementations. Every
// public C entry point invokes provider callbacks through the helpers below,
// so this exception is translated back to ggml_status before it can cross the
// C ABI. native_error remains provider-defined diagnostic data; policy uses
// status and the existing memory-health contract.
#if defined(__GNUC__) || defined(__clang__)
struct __attribute__((visibility("default"))) ggml_backend_exception {
#else
struct ggml_backend_exception {
#endif
    enum ggml_status status;
    int64_t native_error;
};

template <typename Callback>
static inline enum ggml_status ggml_backend_noexcept_status(Callback && callback) noexcept {
    try {
        return callback();
    } catch (const ggml_backend_exception & error) {
        return error.status;
    } catch (const std::bad_alloc &) {
        return GGML_STATUS_ALLOC_FAILED;
    } catch (...) {
        return GGML_STATUS_EXECUTION_FAILED;
    }
}

template <typename Result, typename Callback>
static inline Result ggml_backend_noexcept_or(Callback && callback, Result fallback) noexcept {
    try {
        return callback();
    } catch (...) {
        return fallback;
    }
}

template <typename Callback>
static inline void ggml_backend_noexcept_void(Callback && callback) noexcept {
    try {
        callback();
    } catch (...) {
        // Destruction and legacy void callbacks have no result channel. Their
        // public wrappers are process-safe; status-returning operations use
        // ggml_backend_noexcept_status instead and never silently succeed.
    }
}
#endif

#ifndef OPENASR_BACKEND_ABI_V1
#define OPENASR_BACKEND_ABI_V1 ""
#endif
#ifndef OPENASR_BACKEND_PROVIDER_V1
#define OPENASR_BACKEND_PROVIDER_V1 ""
#endif

#ifdef  __cplusplus
extern "C" {
#endif

    // The buffer type and graph optimization interfaces changed layout.
    // Reject older dynamically loaded providers before reading those interfaces.
    #define GGML_BACKEND_API_VERSION 4

    //
    // Backend buffer type
    //

    struct ggml_backend_buffer_type_i {
        const char *          (*get_name)        (ggml_backend_buffer_type_t buft);
        // allocate a buffer of this type
        ggml_backend_buffer_t (*alloc_buffer)    (ggml_backend_buffer_type_t buft, size_t size);
        // (optional) allocate tensors from a list into a buffer of this type (defaults to alloc_buffer + linear allocator)
        ggml_backend_buffer_t (*alloc_buffer_n)  (ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
        // tensor alignment
        size_t                (*get_alignment)   (ggml_backend_buffer_type_t buft);
        // (optional) max buffer size that can be allocated (defaults to SIZE_MAX)
        size_t                (*get_max_size)    (ggml_backend_buffer_type_t buft);
        // (optional) data size needed to allocate the tensor, including padding (defaults to ggml_nbytes)
        size_t                (*get_alloc_size)  (ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
        // (optional) total data size needed to allocate the given tensors, including padding and splitting (defaults to per-tensor get_alloc_size)
        size_t                (*get_alloc_size_n)(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
        // (optional) check if tensor data is in host memory and uses standard ggml tensor layout (defaults to false)
        bool                  (*is_host)         (ggml_backend_buffer_type_t buft);
    };

    struct ggml_backend_buffer_type {
        struct ggml_backend_buffer_type_i  iface;
        ggml_backend_dev_t device;
        void * context;
    };

    // [TAG_ALLOC_SIZE_EXPAND]
    // returns true for ops that may require additional memory for fleeting data on some backends,
    // i.e. the backend buffer type's get_alloc_size may return more than ggml_nbytes for the output tensor
    GGML_API bool ggml_op_alloc_size_may_expand(enum ggml_op op);

    //
    // Backend buffer
    //

    // TODO: remove `set_tensor`, `get_tensor`, `set_tensor_2d`, `get_tensor_2d` and `cpy_tensor` from the buffer interface
    //       they are superseded by the `set_tensor_n`, `get_tensor_n`, `cpy_tensor_n` interface
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30881#discussion_r4400299490
    struct ggml_backend_buffer_i {
        // (optional) free the buffer
        void         (*free_buffer)  (ggml_backend_buffer_t buffer);
        // base address of the buffer
        void *       (*get_base)     (ggml_backend_buffer_t buffer);
        // (optional) initialize a tensor in the buffer (eg. add tensor extras)
        enum ggml_status (*init_tensor)(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
        // (optional) fill tensor data with a value, ggml_backend_tensor_memset falls back to set_tensor
        void         (*memset_tensor)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);
        // tensor data access
        void         (*set_tensor)   (ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
        void         (*get_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
        // (optional) 2d data copies
        void         (*set_tensor_2d)(ggml_backend_buffer_t buffer,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        void         (*get_tensor_2d)(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

        // (optional) tensor copy: dst is in the buffer, src may be in any buffer, including buffers from a different backend (return false if not supported)
        bool         (*cpy_tensor)   (ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst);
        // clear the entire buffer
        void         (*clear)        (ggml_backend_buffer_t buffer, uint8_t value);
        // (optional) reset any internal state due to tensor initialization, such as tensor extras
        void         (*reset)        (ggml_backend_buffer_t buffer);
        // (optional) batched tensor data copies
        void         (*set_tensor_n) (ggml_backend_buffer_t buffer,       struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
        void         (*get_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors,       void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors);
        // (optional) batched tensor copies: returns true if all copies were performed, false if unsupported and no copies were performed
        bool         (*cpy_tensor_n) (ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors);
    };

    struct ggml_backend_buffer {
        struct ggml_backend_buffer_i  iface;
        ggml_backend_buffer_type_t    buft;
        void * context;
        size_t size;
        enum ggml_backend_buffer_usage usage;
    };

    GGML_API ggml_backend_buffer_t ggml_backend_buffer_init(
                   ggml_backend_buffer_type_t buft,
            struct ggml_backend_buffer_i      iface,
                   void *                     context,
                   size_t                     size);

    // do not use directly, use ggml_backend_tensor_copy instead
    GGML_API bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst);

    // multi-buffer
    // buffer that contains a collection of buffers
    GGML_API ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers);
    GGML_API bool                  ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer);
    GGML_API void                  ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);
    GGML_API void                  ggml_backend_meta_buffer_set_usage (ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);

    //
    // Backend (meta)
    //

    GGML_API bool ggml_backend_is_meta       (ggml_backend_t backend);
    GGML_API bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf);
    GGML_API bool ggml_backend_buft_is_meta  (ggml_backend_buffer_type_t buft);

    GGML_API size_t         ggml_backend_meta_n_backends    (ggml_backend_t meta_backend);
    GGML_API ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index);

    //
    // Backend (stream)
    //

    // Merge queue submission with the terminal completion/drain result. Keep
    // the strongest concrete failure: a poison repeat after device loss must
    // not erase the causal DEVICE_LOST, and cancellation must never hide a
    // capacity/validation/provider failure observed at the same boundary.
    static inline enum ggml_status ggml_backend_status_merge(
            enum ggml_status submitted, enum ggml_status completed) {
        if (submitted == GGML_STATUS_DEVICE_LOST || completed == GGML_STATUS_DEVICE_LOST) return GGML_STATUS_DEVICE_LOST;
        if (submitted == GGML_STATUS_BACKEND_POISONED || completed == GGML_STATUS_BACKEND_POISONED) return GGML_STATUS_BACKEND_POISONED;
        if (submitted == GGML_STATUS_EXECUTION_FAILED || completed == GGML_STATUS_EXECUTION_FAILED) return GGML_STATUS_EXECUTION_FAILED;
        if (submitted == GGML_STATUS_ALLOC_FAILED || completed == GGML_STATUS_ALLOC_FAILED) return GGML_STATUS_ALLOC_FAILED;
        if (submitted == GGML_STATUS_FAILED || completed == GGML_STATUS_FAILED) return GGML_STATUS_FAILED;
        if (submitted == GGML_STATUS_ABORTED || completed == GGML_STATUS_ABORTED) return GGML_STATUS_ABORTED;
        return GGML_STATUS_SUCCESS;
    }

    // Compute-scoped cancellation state shared by native backend adapters.
    // The public backend layer installs and clears this state on the same host
    // thread around one synchronous graph-compute call. Backends may poll it at
    // safe submission boundaries; once observed, cancellation stays sticky
    // until the public layer clears the context after draining pending work.
    struct ggml_backend_abort_context {
        ggml_abort_callback callback;
        void * callback_data;
        struct ggml_backend_graph_cancel_capability * cancel_capability;
        bool observed;
    };

    static inline void ggml_backend_abort_context_set(
            struct ggml_backend_abort_context * ctx,
            ggml_abort_callback callback, void * callback_data,
            struct ggml_backend_graph_cancel_capability * cancel_capability) {
        ctx->callback = callback;
        ctx->callback_data = callback != NULL ? callback_data : NULL;
        ctx->cancel_capability = callback != NULL ? cancel_capability : NULL;
        ctx->observed = false;
    }

    static inline void ggml_backend_abort_context_mark_native(
            struct ggml_backend_abort_context * ctx,
            enum ggml_backend_graph_cancel_observation_granularity observation_granularity) {
        if (ctx->callback != NULL && ctx->cancel_capability != NULL) {
            ctx->cancel_capability->mechanism = GGML_BACKEND_GRAPH_CANCEL_NATIVE;
            ctx->cancel_capability->observation_granularity = observation_granularity;
        }
    }

    static inline bool ggml_backend_abort_context_requested(struct ggml_backend_abort_context * ctx) {
        if (!ctx->observed && ctx->callback != NULL) {
            ctx->observed = ctx->callback(ctx->callback_data);
        }
        return ctx->observed;
    }

    static inline enum ggml_status ggml_backend_abort_context_status(
            struct ggml_backend_abort_context * ctx, enum ggml_status status) {
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        return ggml_backend_abort_context_requested(ctx) ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS;
    }

    // passed to graph_optimize so the backend can add allocation dependencies:
    // if the backend executes parts of the graph out of order (e.g. on concurrent streams),
    // it must keep the affected tensors allocated until a node where execution is known to have joined
    struct ggml_backend_graph_optimize_params {
        // keep `tensor` allocated at least until `until` (a node of the same graph) has been computed
        // can be called multiple times for the same tensor: the longest lifetime applies
        void (*add_alloc_dep)(void * user_data, struct ggml_tensor * tensor, struct ggml_tensor * until);

        // reserve `nbytes` of memory in the compute buffer of the backend, e.g. for data that several nodes share
        // the memory is reserved from before `first` is computed until `last` has been computed: outside of that range the
        // allocator can give it to other tensors, so its contents do not carry over between evaluations of the graph
        // `first` and `last` are nodes of the same graph, and `last` must not come before `first` in the optimized graph
        // returns a 1-d GGML_TYPE_I8 tensor that is not a node of the graph, its data is set when the graph is allocated
        // the backend can keep references to the tensor itself until the scheduler splits the next graph
        struct ggml_tensor * (*add_scratch)(void * user_data, size_t nbytes, struct ggml_tensor * first, struct ggml_tensor * last);

        void * user_data;
    };

    struct ggml_backend_i {
        const char * (*get_name)(ggml_backend_t backend);

        void (*free)(ggml_backend_t backend);

        // (optional) asynchronous tensor data access
        enum ggml_status (*set_tensor_async)   (ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
        enum ggml_status (*get_tensor_async)   (ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
        enum ggml_status (*set_tensor_2d_async)(ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        enum ggml_status (*get_tensor_2d_async)(ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
        enum ggml_status (*cpy_tensor_async)(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst);

        // (optional) complete all pending operations. A successful return means
        // the operation's terminal status was observed and no work remains pending.
        enum ggml_status (*synchronize)(ggml_backend_t backend);

        // (optional) graph plans (not used currently)
        // compute graph with a plan
        ggml_backend_graph_plan_t (*graph_plan_create) (ggml_backend_t backend, const struct ggml_cgraph * cgraph);
        void                      (*graph_plan_free)   (ggml_backend_t backend, ggml_backend_graph_plan_t plan);
        // update the plan with a new graph - this should be faster than creating a new plan when the graph has the same topology
        void                      (*graph_plan_update) (ggml_backend_t backend, ggml_backend_graph_plan_t plan, const struct ggml_cgraph * cgraph);
        // compute the graph with the plan
        enum ggml_status          (*graph_plan_compute)(ggml_backend_t backend, ggml_backend_graph_plan_t plan);

        // compute graph (always async if supported by the backend)
        enum ggml_status          (*graph_compute)     (ggml_backend_t backend, struct ggml_cgraph * cgraph);

        // Event submission is typed so scheduler boundaries can preserve a
        // backend error instead of converting it to a process-wide failure.
        enum ggml_status (*event_record_status) (ggml_backend_t backend, ggml_backend_event_t event);
        enum ggml_status (*event_wait_status)   (ggml_backend_t backend, ggml_backend_event_t event);

        // (optional) sort/optimize the nodes in the graph
        void                      (*graph_optimize)    (ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params);
    };

    struct ggml_backend {
        ggml_guid_t guid;
        struct ggml_backend_i iface;
        ggml_backend_dev_t device;
        void * context;
    };

    struct ggml_backend_event {
        struct ggml_backend_device * device;
        void * context;
    };

    //
    // Backend device
    //

    // Note: if additional properties are needed, we should add a struct with all of them
    //       the current functions to obtain the properties can remain, since they are more convenient for often used properties
    struct ggml_backend_device_i {
        // device name: short identifier for this device, such as "CPU" or "CUDA0"
        const char * (*get_name)(ggml_backend_dev_t dev);

        // device description: short informative description of the device, could be the model name
        const char * (*get_description)(ggml_backend_dev_t dev);

        // device memory in bytes: 0 bytes to indicate no memory to report
        void         (*get_memory)(ggml_backend_dev_t dev, size_t * free, size_t * total);

        // device type
        enum ggml_backend_dev_type (*get_type)(ggml_backend_dev_t dev);

        // device properties
        void (*get_props)(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props);

        // backend (stream) initialization
        ggml_backend_t (*init_backend)(ggml_backend_dev_t dev, const char * params);

        // preferred buffer type
        ggml_backend_buffer_type_t (*get_buffer_type)(ggml_backend_dev_t dev);

        // (optional) host buffer type (in system memory, typically this is a pinned memory buffer for faster transfers between host and device)
        ggml_backend_buffer_type_t (*get_host_buffer_type)(ggml_backend_dev_t dev);

        // (optional) buffer from pointer: create a buffer from a host pointer (useful for memory mapped models and importing data from other libraries)
        ggml_backend_buffer_t (*buffer_from_host_ptr)(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size);

        // check if the backend can compute an operation
        bool (*supports_op)(ggml_backend_dev_t dev, const struct ggml_tensor * op);

        // check if the backend can use tensors allocated in a buffer type
        bool (*supports_buft)(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft);

        // (optional) check if the backend wants to run an operation, even if the weights are allocated in an incompatible buffer
        // these should be expensive operations that may benefit from running on this backend instead of the CPU backend
        bool (*offload_op)(ggml_backend_dev_t dev, const struct ggml_tensor * op);

        // (optional) event synchronization
        ggml_backend_event_t (*event_new)         (ggml_backend_dev_t dev);
        void                 (*event_free)        (ggml_backend_dev_t dev, ggml_backend_event_t event);
        enum ggml_status     (*event_synchronize) (ggml_backend_dev_t dev, ggml_backend_event_t event);
    };

    struct ggml_backend_device {
        struct ggml_backend_device_i iface;
        ggml_backend_reg_t reg;
        void * context;
    };

    //
    // Backend (reg)
    //

    struct ggml_backend_reg_i {
        const char * (*get_name)(ggml_backend_reg_t reg);

        // enumerate available devices
        size_t             (*get_device_count)(ggml_backend_reg_t reg);
        ggml_backend_dev_t (*get_device)(ggml_backend_reg_t reg, size_t index);

        // (optional) get a pointer to a function in the backend
        // backends can add custom functions that are not part of the standard ggml-backend interface
        void * (*get_proc_address)(ggml_backend_reg_t reg, const char * name);
    };

    struct ggml_backend_reg {
        int api_version; // initialize to GGML_BACKEND_API_VERSION
        struct ggml_backend_reg_i iface;
        void * context;
    };

    // Add backend dynamic loading support to the backend

    // Initialize the backend
    typedef ggml_backend_reg_t (*ggml_backend_init_t)(void);
    // Optional: obtain a score for the backend based on the system configuration
    // Higher scores are preferred, 0 means the backend is not supported in the current system
    typedef int                (*ggml_backend_score_t)(void);

#ifdef GGML_BACKEND_DL
#    ifdef __cplusplus
#        define GGML_BACKEND_DL_IMPL(reg_fn)                             \
            extern "C" {                                                 \
            GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void); \
            GGML_BACKEND_API const char * openasr_ggml_backend_abi_v1(void); \
            GGML_BACKEND_API const char * openasr_ggml_backend_provider_v1(void); \
            }                                                            \
            const char * openasr_ggml_backend_abi_v1(void) {              \
                return OPENASR_BACKEND_ABI_V1;                            \
            }                                                            \
            const char * openasr_ggml_backend_provider_v1(void) {         \
                return OPENASR_BACKEND_PROVIDER_V1;                       \
            }                                                            \
            ggml_backend_reg_t ggml_backend_init(void) {                 \
                return reg_fn();                                         \
            }
#        define GGML_BACKEND_DL_SCORE_IMPL(score_fn)       \
            extern "C" {                                   \
            GGML_BACKEND_API int ggml_backend_score(void); \
            }                                              \
            int ggml_backend_score(void) {                 \
                return score_fn();                         \
            }
#    else
#        define GGML_BACKEND_DL_IMPL(reg_fn)                              \
            GGML_BACKEND_API ggml_backend_reg_t ggml_backend_init(void);  \
            GGML_BACKEND_API const char * openasr_ggml_backend_abi_v1(void); \
            GGML_BACKEND_API const char * openasr_ggml_backend_provider_v1(void); \
            const char * openasr_ggml_backend_abi_v1(void) {               \
                return OPENASR_BACKEND_ABI_V1;                             \
            }                                                             \
            const char * openasr_ggml_backend_provider_v1(void) {          \
                return OPENASR_BACKEND_PROVIDER_V1;                        \
            }                                                             \
            ggml_backend_reg_t                  ggml_backend_init(void) { \
                return reg_fn();                                          \
            }
#        define GGML_BACKEND_DL_SCORE_IMPL(score_fn)        \
            GGML_BACKEND_API int ggml_backend_score(void);  \
            int                  ggml_backend_score(void) { \
                return score_fn();                          \
            }
#    endif
#else
#    define GGML_BACKEND_DL_IMPL(reg_fn)
#    define GGML_BACKEND_DL_SCORE_IMPL(score_fn)
#endif

#ifdef  __cplusplus
}
#endif
