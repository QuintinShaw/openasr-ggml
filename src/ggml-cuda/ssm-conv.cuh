#include "common-context.cuh"

static constexpr bool ggml_cuda_ssm_conv_supports_d_conv(int64_t d_conv) {
    switch (d_conv) {
        case 2:
        case 3:
        case 4:
        case 5:
        case 7:
        case 9:
        case 15:
        case 20:
            return true;
        default:
            return false;
    }
}

static inline bool ggml_cuda_ssm_conv_supports_shape(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return src0->ne[0] == src1->ne[0] - 1 + dst->ne[1] &&
           src0->ne[1] == src1->ne[1] &&
           src0->ne[1] == dst->ne[0] &&
           src0->ne[2] == dst->ne[2] &&
           src0->ne[3] == 1 &&
           src1->ne[2] == 1 &&
           src1->ne[3] == 1 &&
           dst->ne[3] == 1 &&
           dst->nb[0] == ggml_element_size(dst);
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// ssm_conv + silu on [window | x] without the concat: the d_conv - 1 window columns are read from the recurrent
// state, x in place, and the last n_dst columns of [window | x] are stored back. strides in elements
struct ggml_cuda_ssm_conv_state {
    const float *   state;    // element (channel, column, seq) is at channel*state_sc + column*state_sj + seq*state_ss
    int64_t         state_sc;
    int64_t         state_sj;
    int64_t         state_ss;
    const int32_t * cols;     // [d_conv - 1] window columns per seq, null: the first d_conv - 1 columns
    int64_t         cols_ss;
    const float *   x;        // [channels, n_t] per seq
    int64_t         x_st;
    int64_t         x_ss;
    float *         store;    // as state
    int64_t         store_sc;
    int64_t         store_sj;
    int64_t         store_ss;
    int64_t         n_dst;
};

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst);
