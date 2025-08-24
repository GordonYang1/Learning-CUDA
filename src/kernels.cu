#include <vector>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cfloat>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <climits>

#include "../tester/utils.h"

// ====================== kthLargest Implementation ======================

// Kernel for parallel bitonic sort step
template <typename T>
__global__ void bitonicSortStep(T* d_data, int j, int k, int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int ixj = i ^ j;
    
    if (ixj > i && i < n && ixj < n) {
        bool ascending = ((i & k) == 0);
        
        if ((d_data[i] < d_data[ixj]) == ascending) {
            // Swap for descending order (we want kth largest)
            T temp = d_data[i];
            d_data[i] = d_data[ixj];
            d_data[ixj] = temp;
        }
    }
}

// Helper function to get next power of 2
inline int nextPowerOf2(int n) {
    int power = 1;
    while (power < n) power *= 2;
    return power;
}

template <typename T>
T kthLargest(const std::vector<T>& h_input, size_t k) {
    // Input validation
    if (h_input.empty() || k == 0 || k > h_input.size()) {
        return T(-100);
    }
    
    size_t n = h_input.size();
    size_t padded_n = nextPowerOf2(n);
    
    // Allocate device memory
    T* d_data;
    CUDA_CHECK(cudaMalloc(&d_data, padded_n * sizeof(T)));
    
    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_data, h_input.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    
    // Pad with minimum values for sorting
    if (padded_n > n) {
        T min_val = std::is_same<T, int>::value ? INT_MIN : -FLT_MAX;
        std::vector<T> padding(padded_n - n, min_val);
        CUDA_CHECK(cudaMemcpy(d_data + n, padding.data(), 
                             (padded_n - n) * sizeof(T), cudaMemcpyHostToDevice));
    }
    
    // Bitonic sort on GPU
    int threadsPerBlock = 256;
    int blocksPerGrid = (padded_n + threadsPerBlock - 1) / threadsPerBlock;
    
    // Bitonic sort main loop
    for (int k_sort = 2; k_sort <= padded_n; k_sort *= 2) {
        for (int j = k_sort / 2; j > 0; j /= 2) {
            bitonicSortStep<<<blocksPerGrid, threadsPerBlock>>>(d_data, j, k_sort, padded_n);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    
    // Copy back the k-th element (k is 1-based)
    T result;
    CUDA_CHECK(cudaMemcpy(&result, d_data + (k - 1), sizeof(T), cudaMemcpyDeviceToHost));
    
    // Clean up
    CUDA_CHECK(cudaFree(d_data));
    
    return result;
}

// ======================  Flash Attention Implementation ======================

// 优化的配置参数
#define BLOCK_SIZE_M 32  // 减小块大小以提高稳定性
#define BLOCK_SIZE_N 32  
#define BLOCK_SIZE_K 8   
#define THREADS_PER_BLOCK 256
#define WARP_SIZE 32

// 根据GPU架构优化的配置
#define OPTIMAL_THREADS_PER_BLOCK 128  
#define MAX_BLOCKS_PER_SM 4            

// ====================== Flash Attention实现 ======================

// 简单但正确的注意力分数计算
__global__ void computeAttentionScores(
    const float* Q, const float* K, float* scores,
    int batch_size, int tgt_seq_len, int src_seq_len,
    int query_heads, int kv_heads, int head_dim,
    float scale, bool is_causal) {
    
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int tgt_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tgt_idx >= tgt_seq_len) return;
    
    // 处理GQA: 映射查询头到键值头
    int kv_head_idx = head_idx / (query_heads / kv_heads);
    
    // 计算基地址
    int q_offset = batch_idx * tgt_seq_len * query_heads * head_dim +
                   tgt_idx * query_heads * head_dim +
                   head_idx * head_dim;
    
    int k_base_offset = batch_idx * src_seq_len * kv_heads * head_dim +
                        kv_head_idx * head_dim;
    
    int score_offset = batch_idx * query_heads * tgt_seq_len * src_seq_len +
                       head_idx * tgt_seq_len * src_seq_len +
                       tgt_idx * src_seq_len;
    
    // 计算与所有K的点积
    for (int src_idx = 0; src_idx < src_seq_len; src_idx++) {
        // 应用因果掩码
        if (is_causal && src_idx > tgt_idx) {
            scores[score_offset + src_idx] = -INFINITY;
            continue;
        }
        
        float dot_product = 0.0f;
        int k_offset = k_base_offset + src_idx * kv_heads * head_dim;
        
        // 计算Q @ K^T，使用循环展开优化
        int d = 0;
        for (; d <= head_dim - 4; d += 4) {
            dot_product += Q[q_offset + d] * K[k_offset + d];
            dot_product += Q[q_offset + d + 1] * K[k_offset + d + 1];
            dot_product += Q[q_offset + d + 2] * K[k_offset + d + 2];
            dot_product += Q[q_offset + d + 3] * K[k_offset + d + 3];
        }
        for (; d < head_dim; d++) {
            dot_product += Q[q_offset + d] * K[k_offset + d];
        }
        
        scores[score_offset + src_idx] = dot_product * scale;
    }
}

// Softmax计算（使用warp级优化）
__global__ void softmaxKernel(
    float* scores, int batch_size, int query_heads,
    int tgt_seq_len, int src_seq_len) {
    
    extern __shared__ float shared_data[];
    
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int tgt_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tgt_idx >= tgt_seq_len) return;
    
    int offset = batch_idx * query_heads * tgt_seq_len * src_seq_len +
                 head_idx * tgt_seq_len * src_seq_len +
                 tgt_idx * src_seq_len;
    
    // 找最大值以保证数值稳定性
    float max_val = -INFINITY;
    for (int i = 0; i < src_seq_len; i++) {
        max_val = fmaxf(max_val, scores[offset + i]);
    }
    
    // 计算exp并求和
    float sum = 0.0f;
    for (int i = 0; i < src_seq_len; i++) {
        float exp_val = expf(scores[offset + i] - max_val);
        scores[offset + i] = exp_val;
        sum += exp_val;
    }
    
    // 归一化
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < src_seq_len; i++) {
        scores[offset + i] *= inv_sum;
    }
}

// 计算注意力输出
__global__ void computeAttentionOutput(
    const float* attn_weights, const float* V, float* output,
    int batch_size, int tgt_seq_len, int src_seq_len,
    int query_heads, int kv_heads, int head_dim) {
    
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int tgt_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tgt_idx >= tgt_seq_len) return;
    
    // 处理GQA
    int kv_head_idx = head_idx / (query_heads / kv_heads);
    
    int weight_offset = batch_idx * query_heads * tgt_seq_len * src_seq_len +
                        head_idx * tgt_seq_len * src_seq_len +
                        tgt_idx * src_seq_len;
    
    int v_base_offset = batch_idx * src_seq_len * kv_heads * head_dim +
                        kv_head_idx * head_dim;
    
    int out_offset = batch_idx * tgt_seq_len * query_heads * head_dim +
                     tgt_idx * query_heads * head_dim +
                     head_idx * head_dim;
    
    // 计算加权值的和
    for (int d = 0; d < head_dim; d++) {
        float sum = 0.0f;
        
        // 使用循环展开优化
        int src_idx = 0;
        for (; src_idx <= src_seq_len - 4; src_idx += 4) {
            int v_offset0 = v_base_offset + src_idx * kv_heads * head_dim + d;
            int v_offset1 = v_base_offset + (src_idx + 1) * kv_heads * head_dim + d;
            int v_offset2 = v_base_offset + (src_idx + 2) * kv_heads * head_dim + d;
            int v_offset3 = v_base_offset + (src_idx + 3) * kv_heads * head_dim + d;
            
            sum += attn_weights[weight_offset + src_idx] * V[v_offset0];
            sum += attn_weights[weight_offset + src_idx + 1] * V[v_offset1];
            sum += attn_weights[weight_offset + src_idx + 2] * V[v_offset2];
            sum += attn_weights[weight_offset + src_idx + 3] * V[v_offset3];
        }
        
        for (; src_idx < src_seq_len; src_idx++) {
            int v_offset = v_base_offset + src_idx * kv_heads * head_dim + d;
            sum += attn_weights[weight_offset + src_idx] * V[v_offset];
        }
        
        output[out_offset + d] = sum;
    }
}

// ====================== 主函数：Flash Attention ======================
template <typename T>
void flashAttention(const std::vector<T>& h_q, const std::vector<T>& h_k,
                    const std::vector<T>& h_v, std::vector<T>& h_o,
                    int batch_size, int target_seq_len, int src_seq_len, 
                    int query_heads, int kv_heads, int head_dim, bool is_causal) {
    
    // 验证GQA配置
    if (query_heads % kv_heads != 0) {
        throw std::runtime_error("query_heads must be divisible by kv_heads for GQA");
    }
    
    // 计算大小
    size_t q_size = batch_size * target_seq_len * query_heads * head_dim;
    size_t kv_size = batch_size * src_seq_len * kv_heads * head_dim;
    size_t scores_size = batch_size * query_heads * target_seq_len * src_seq_len;
    size_t o_size = q_size;
    
    // 分配设备内存
    float *d_q, *d_k, *d_v, *d_scores, *d_o;
    CUDA_CHECK(cudaMalloc(&d_q, q_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, kv_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, kv_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scores, scores_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, o_size * sizeof(float)));
    
    // 复制输入数据到设备
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kv_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kv_size * sizeof(float), cudaMemcpyHostToDevice));
    
    // 计算缩放因子
    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    
    // 优化的内核启动配置
    
    // 步骤1：计算注意力分数
    {
        int threadsPerBlock = 256;
        int blocksX = (target_seq_len + threadsPerBlock - 1) / threadsPerBlock;
        dim3 gridDim(blocksX, query_heads, batch_size);
        
        computeAttentionScores<<<gridDim, threadsPerBlock>>>(
            d_q, d_k, d_scores, batch_size, target_seq_len, src_seq_len,
            query_heads, kv_heads, head_dim, scale, is_causal);
        CUDA_CHECK(cudaGetLastError());
    }
    
    // 步骤2：应用softmax
    {
        int threadsPerBlock = 256;
        int blocksX = (target_seq_len + threadsPerBlock - 1) / threadsPerBlock;
        dim3 gridDim(blocksX, query_heads, batch_size);
        
        softmaxKernel<<<gridDim, threadsPerBlock>>>(
            d_scores, batch_size, query_heads, target_seq_len, src_seq_len);
        CUDA_CHECK(cudaGetLastError());
    }
    
    // 步骤3：计算输出
    {
        int threadsPerBlock = 256;
        int blocksX = (target_seq_len + threadsPerBlock - 1) / threadsPerBlock;
        dim3 gridDim(blocksX, query_heads, batch_size);
        
        computeAttentionOutput<<<gridDim, threadsPerBlock>>>(
            d_scores, d_v, d_o, batch_size, target_seq_len, src_seq_len,
            query_heads, kv_heads, head_dim);
        CUDA_CHECK(cudaGetLastError());
    }
    
    // 等待所有内核完成
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // 复制结果回主机
    h_o.resize(o_size);
    CUDA_CHECK(cudaMemcpy(h_o.data(), d_o, o_size * sizeof(float), cudaMemcpyDeviceToHost));
    
    // 清理
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_o));
}

// *********************************************************************
// Explicit Template Instantiations (REQUIRED FOR LINKING WITH TESTER.O)
// DO NOT MODIFY THIS SECTION
// *********************************************************************
template int kthLargest<int>(const std::vector<int>&, size_t);
template float kthLargest<float>(const std::vector<float>&, size_t);
template void flashAttention<float>(const std::vector<float>&, const std::vector<float>&,
  const std::vector<float>&, std::vector<float>&,
  int, int, int, int, int, int, bool);