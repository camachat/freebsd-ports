diff --git src/ggml-cuda/fusion.cu src/ggml-cuda/fusion.cu
index 99b5f615..087d6d0c 100644
--- src/ggml-cuda/fusion.cu
+++ src/ggml-cuda/fusion.cu
@@ -9,6 +9,7 @@
 #include "inkling2.cuh"
 #include "mm.cuh"
 #include "mmq-few.cuh"
+#include "mmq-moe.cuh"
 #include "mmvf.cuh"
 #include "mmvq.cuh"
 #include "moe-weighted-reduction.cuh"
@@ -392,6 +393,10 @@ static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_t
         return false;
     }
 
+    if (is_id && ggml_cuda_should_use_mmq_moe(x_up, gate->src[0], y, up->src[2], device)) {
+        return true;
+    }
+
     // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
     return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
 }
diff --git src/ggml-cuda/getrows.cu src/ggml-cuda/getrows.cu
index 9a7d7a99..1338864b 100644
--- src/ggml-cuda/getrows.cu
+++ src/ggml-cuda/getrows.cu
@@ -132,6 +132,42 @@ static __global__ void k_get_rows_float_vec(
     }
 }
 
+template<typename src0_t, typename dst_t, bool is_1d>
+static __global__ void k_get_rows_float_tiny(
+        const src0_t * src0, const int32_t * src1, dst_t * dst,
+        const int64_t n, const size_t s1, const size_t nb01, const size_t s10,
+        const int64_t ne00, const int64_t ne10, const int64_t ne11,
+        const uint3 ne00_fdv, const uint3 ne10_fdv, const uint3 ne11_fdv,
+        const size_t s2, const size_t s3, const size_t nb02, const size_t nb03, const size_t s11, const size_t s12) {
+    ggml_cuda_pdl_sync();
+    const auto copy_value = [&](int64_t i00, int64_t i10, int64_t i11, int64_t i12) {
+        const int i01 = src1[i10*s10 + i11*s11 + i12*s12];
+        const src0_t * src0_row = (const src0_t *) ((const char *) src0 + i01*nb01 + i11*nb02 + i12*nb03);
+        dst[i10*s1 + i11*s2 + i12*s3 + i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);
+    };
+
+    if (is_1d || n <= INT_MAX) {
+        const uint32_t i = blockIdx.x*blockDim.x + threadIdx.x;
+        if (i >= (uint32_t) n) {
+            return;
+        }
+        if constexpr (is_1d) {
+            copy_value(0, i, 0, 0);
+        } else {
+            const uint2 dm00 = fast_div_modulo(i, ne00_fdv);
+            const uint2 dm10 = fast_div_modulo(dm00.x, ne10_fdv);
+            const uint2 dm11 = fast_div_modulo(dm10.x, ne11_fdv);
+            copy_value(dm00.y, dm10.y, dm11.y, dm11.x);
+        }
+    } else {
+        for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
+            const int64_t row = i / ne00;
+            const int64_t batch = row / ne10;
+            copy_value(i % ne00, row % ne10, batch % ne11, batch / ne11);
+        }
+    }
+}
+
 template<typename grad_t, typename dst_t>
 static __global__ void k_get_rows_back_float(
         const grad_t * __restrict__ grad, const int32_t * __restrict__ rows, dst_t * __restrict__ dst,
@@ -255,6 +291,28 @@ static void get_rows_cuda_float(
 
     GGML_ASSERT(ne12 > 0);
     GGML_ASSERT(ne11 <= std::numeric_limits<uint32_t>::max() / ne12);
+
+    if (ne00 <= 32) {
+        const int64_t n = ne00*ne10*ne11*ne12;
+        if (n == 0) {
+            return;
+        }
+
+        const dim3 block_nums((unsigned int) std::min<int64_t>((n + CUDA_GET_ROWS_BLOCK_SIZE - 1) / CUDA_GET_ROWS_BLOCK_SIZE, INT_MAX), 1, 1);
+        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{block_nums, block_dims, 0, stream};
+        const bool is_1d = ne00 == 1 && ne11 == 1 && ne12 == 1 && n <= UINT32_MAX;
+        // The intermediate sum in fastdiv() must fit in 32 bits.
+        const bool use_fastdiv = !is_1d && n <= INT_MAX;
+        const auto kernel = is_1d ? k_get_rows_float_tiny<src0_t, dst_t, true> : k_get_rows_float_tiny<src0_t, dst_t, false>;
+        ggml_cuda_kernel_launch(kernel, launch_params,
+            src0_d, src1_d, dst_d, n, s1, nb01, s10, ne00, ne10, ne11,
+            use_fastdiv ? init_fastdiv_values(ne00) : uint3{},
+            use_fastdiv ? init_fastdiv_values(ne10) : uint3{},
+            use_fastdiv ? init_fastdiv_values(ne11) : uint3{},
+            s2, s3, nb02, nb03, s11, s12);
+        return;
+    }
+
     const uint3 ne12_fdv = init_fastdiv_values(ne12);
 
     if constexpr (std::is_same<src0_t, dst_t>::value) {
diff --git src/ggml-cuda/mmq-moe-common.cuh src/ggml-cuda/mmq-moe-common.cuh
new file mode 100644
index 00000000..6f3d32b9
--- /dev/null
+++ src/ggml-cuda/mmq-moe-common.cuh
@@ -0,0 +1,98 @@
+#pragma once
+
+#include "common-fastdiv.cuh"
+#include "common-reduce.cuh"
+#include "cp-async.cuh"
+#include "mmid.cuh"
+#include "quantize-types.cuh"
+
+// Device code shared by the MMQ kernels for MUL_MAT_ID in which a persistent block runs several tiles.
+
+#if defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
+// Finds the tiles u, u + step, ... Tile u has the row tile u % nti of the non-empty tile_spec entry u / nti, empty entries are skipped.
+// The lanes of a warp read tile_spec together, so all of them need to call each function.
+struct ggml_cuda_mm_id_tile_iter {
+    const ggml_cuda_mm_id_tile_spec * tile_spec;
+    int   ntj;                          // tile_spec entries
+    uint3 nti;                          // row tiles per entry
+    int   u;
+    int   m    = -1;                    // non-empty entry of spec
+    int   jt   = -1;                    // tile_spec entry of spec
+    bool  done = false;                 // no more tiles, spec is not valid
+    int4  spec = make_int4(0, 0, 0, 0); // expert, col_low, col_high, row tile
+    int3  ahead;                        // entry jt + 1 + lane: expert, col_low, col_high
+
+    __device__ __forceinline__ ggml_cuda_mm_id_tile_iter(
+            const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int ntj, const uint3 nti, const int u) :
+            tile_spec(tile_spec), ntj(ntj), nti(nti), u(u) {
+        look_ahead();
+        find();
+    }
+
+    __device__ __forceinline__ void next(const int step) {
+        u += step;
+        find();
+    }
+
+private:
+    __device__ __forceinline__ void look_ahead() {
+        const int i = jt + 1 + (int) threadIdx.x;
+        ahead = make_int3(0, 0, 0);
+        if (i < ntj) {
+            // Without the padding: the compiler reuses the register of an unused value, and the next write to it waits for this load and for the
+            // weight loads of the caller on the same scoreboard. This made mul_mat_q_moe up to 9% slower on Blackwell, depending on the compiler.
+            const int2 lo = *(const int2 *) (tile_spec + i);
+            ahead = make_int3(lo.x, lo.y, tile_spec[i].col_high);
+        }
+    }
+
+    __device__ __forceinline__ void find() {
+        const uint2 dm = fast_div_modulo(u, nti);
+        int delta = dm.x - m; // non-empty entries to advance
+        if (delta > 0) {
+            while (true) {
+                const bool                    nonempty = ahead.y < ahead.z;
+                const ggml_cuda_thread_mask_t mask     = ggml_cuda_ballot(nonempty);
+                const int                     n        = ggml_cuda_popc(mask);
+                if (n >= delta) {
+                    const ggml_cuda_thread_mask_t below = ((ggml_cuda_thread_mask_t) 1 << threadIdx.x) - 1;
+                    const int k = __ffs(ggml_cuda_ballot(nonempty && ggml_cuda_popc(mask & below) == delta - 1)) - 1;
+                    spec.x = ggml_cuda_shfl(ahead.x, k, WARP_SIZE);
+                    spec.y = ggml_cuda_shfl(ahead.y, k, WARP_SIZE);
+                    spec.z = ggml_cuda_shfl(ahead.z, k, WARP_SIZE);
+                    jt += k + 1;
+                    break;
+                }
+                if (jt + WARP_SIZE >= ntj - 1) {
+                    done = true; // the look-ahead reached the end of tile_spec
+                    return;
+                }
+                delta -= n;
+                jt    += WARP_SIZE;
+                look_ahead();
+            }
+            m = dm.x;
+            look_ahead();
+        }
+        spec.w = dm.y;
+    }
+};
+#endif // defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
+
+// Starts to load J src1 columns of 256 values, 2 x J blocks, with all nthreads threads of a block.
+// dst: shared memory, y: first block of the first column, y_stride: bytes between the blocks of a column
+template <int J, int nthreads>
+static __device__ __forceinline__ void ggml_cuda_mmq_moe_load_y_async(const unsigned int dst, const char * __restrict__ y, const int64_t y_stride) {
+    constexpr int CHUNKS_HALF = J*(int) sizeof(block_q8_1_mmq)/16; // 16 bytes each
+    constexpr int CHUNKS      = 2*CHUNKS_HALF;
+    constexpr int ITERS       = (CHUNKS + nthreads - 1)/nthreads;
+    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
+#pragma unroll
+    for (int it = 0; it < ITERS; ++it) {
+        const int c = tid + it*nthreads;
+        if (CHUNKS % nthreads == 0 || c < CHUNKS) {
+            const int h = c >= CHUNKS_HALF;
+            cp_async_cg_16<0>(dst + 16*c, y + h*y_stride + 16*(c - h*CHUNKS_HALF));
+        }
+    }
+}
diff --git src/ggml-cuda/mmq-moe.cu src/ggml-cuda/mmq-moe.cu
new file mode 100644
index 00000000..51cebe6e
--- /dev/null
+++ src/ggml-cuda/mmq-moe.cu
@@ -0,0 +1,430 @@
+#include "mmq-moe.cuh"
+#include "common-arch.cuh"
+#include "common-fastdiv.cuh"
+#include "common-launch.cuh"
+#include "common-math.cuh"
+#include "cp-async.cuh"
+#include "mma.cuh"
+#include "mmid.cuh"
+#include "mmq-moe-common.cuh"
+#include "quantize-unpack.cuh"
+#include "unary.cuh"
+
+using namespace ggml_cuda_mma;
+
+#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
+
+#if defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
+#define GGML_CUDA_MMQ_MOE_AVAILABLE
+#endif // defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
+
+// Kernel for the MUL_MAT_ID Q4_K and Q5_K experts. Each lane loads its part of the weights from VRAM to registers in the order of the tensor core
+// fragments, only src1 goes through shared memory. In the m16n8k32 MMA the ints 2*c and 2*c + 1 of a sub-block are the k ints c and c + 4.
+// src1 uses the same order.
+
+static constexpr int MMQ_MOE_K        = 256; // values per K step, one block
+static constexpr int MMQ_MOE_ROWS     = 8;   // rows of a half fragment
+static constexpr int MMQ_MOE_I        = 128; // weight rows per tile
+static constexpr int MMQ_MOE_NSTAGES  = 2;
+
+static_assert(sizeof(block_q4_K) == 16 + 128,      "bad block_q4_K size");
+static_assert(sizeof(block_q5_K) == 16 + 32 + 128, "bad block_q5_K size");
+
+#ifdef GGML_CUDA_MMQ_MOE_AVAILABLE
+static constexpr __device__ int mmq_moe_nbytes_block(const ggml_type type) {
+    return type == GGML_TYPE_Q5_K ? sizeof(block_q5_K) : sizeof(block_q4_K);
+}
+
+// The part of one block of 8 rows that lane 4*r + c loads: 2 of the 8 ints of each sub-block of row r, and the scales of row r.
+// Both types start with the same 16 bytes of scales and mins and end with the low 4 bits. Q5_K has the high bits in between.
+template <ggml_type type>
+struct mmq_moe_lane {
+    int4 qs[2];
+    int4 sc;
+    int2 qh; // Q5_K: bit 4*h + t of each byte is the high bit of a value in sub-block t of half h
+
+    // x: 8 contiguous rows of nb blocks, kb: block of 256 values
+    __device__ __forceinline__ void load(const char * __restrict__ x, const int kb, const int nb) {
+        const int    r = threadIdx.x / 4;
+        const int    c = threadIdx.x % 4;
+        const char * b = x + (int64_t) (r*nb + kb)*mmq_moe_nbytes_block(type);
+        sc = *(const int4 *) b;
+        if constexpr (type == GGML_TYPE_Q5_K) {
+            qh = *(const int2 *) (b + 16 + 8*c);
+        }
+        b += mmq_moe_nbytes_block(type) - 128;
+#pragma unroll
+        for (int h = 0; h < 2; ++h) {
+            const int2 lo = *(const int2 *) (b + 64*h +  0 + 8*c);
+            const int2 hi = *(const int2 *) (b + 64*h + 32 + 8*c);
+            qs[h] = make_int4(lo.x, lo.y, hi.x, hi.y);
+        }
+    }
+
+    // The 8 values of sub-block t of half h
+    __device__ __forceinline__ int2 values(const int h, const int t) const {
+        const int s   = 4*(t % 2);
+        int2      ret = t < 2 ? make_int2(qs[h].x, qs[h].y) : make_int2(qs[h].z, qs[h].w);
+        ret.x = (ret.x >> s) & 0x0F0F0F0F;
+        ret.y = (ret.y >> s) & 0x0F0F0F0F;
+        if constexpr (type == GGML_TYPE_Q5_K) {
+            ret.x |= ((qh.x >> (4*h + t)) & 0x01010101) << 4;
+            ret.y |= ((qh.y >> (4*h + t)) & 0x01010101) << 4;
+        }
+        return ret;
+    }
+
+    // d of the 8 sub-blocks
+    __device__ __forceinline__ void scales(float (&d)[8]) const {
+        const int u[3] = { sc.y, sc.z, sc.w };
+        const int s[2] = { unpack_scales_q45_K(u, 0), unpack_scales_q45_K(u, 1) };
+        const float ds = __low2float(*(const half2 *) &sc.x);
+#pragma unroll
+        for (int l = 0; l < 8; ++l) {
+            d[l] = ds*float((s[l/4] >> (8*(l % 4))) & 0xFF);
+        }
+    }
+
+    // -min of the sub-blocks 2*c and 2*c + 1
+    __device__ __forceinline__ half2 mins() const {
+        const int   c    = threadIdx.x % 4;
+        const int   u[3] = { sc.y, sc.z, sc.w };
+        const int   m    = (c < 2 ? unpack_scales_q45_K(u, 2) : unpack_scales_q45_K(u, 3)) >> (16*(c % 2)); // constant arguments keep u in registers
+        const float dmin = -__high2float(*(const half2 *) &sc.x);
+        return make_half2(__float2half(dmin*float(m & 0xFF)), __float2half(dmin*float((m >> 8) & 0xFF)));
+    }
+};
+
+static __device__ __forceinline__ void mmq_moe_store(void * __restrict__ dst, const ggml_type type_dst, const int64_t i, const float v) {
+    if (type_dst == GGML_TYPE_BF16) {
+        ((nv_bfloat16 *) dst)[i] = __float2bfloat16(v);
+    } else {
+        ((float *) dst)[i] = v;
+    }
+}
+#endif // GGML_CUDA_MMQ_MOE_AVAILABLE
+
+// src1 of 256 values
+static constexpr __host__ __device__ int mmq_moe_stage_nbytes(const int J) {
+    return MMQ_MOE_K/128*J*(int) sizeof(block_q8_1_mmq);
+}
+
+static constexpr __host__ __device__ int mmq_moe_nbytes_shared(const int J) {
+    return MMQ_MOE_NSTAGES*(16 + 4*J + mmq_moe_stage_nbytes(J));
+}
+
+// One persistent block per SM: block b runs the tiles b, b + gridDim.x, ... The src1 stage (cp.async) and the weight registers of the next K step
+// are loaded while the MMAs of the current one run.
+// has_fusion: x and x_gate are the up and gate weights, a warp has 8 rows of each and dst is the GLU.
+template <ggml_type type, int J, bool has_fusion>
+__launch_bounds__(GGML_CUDA_MMQ_MOE_NTHREADS, 1)
+static __global__ void mul_mat_q_moe(
+        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y,
+        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
+        void * __restrict__ dst, const ggml_type type_dst, const ggml_glu_op glu_op, const float glu_limit,
+        const int nsteps, const int ngroups_channel, const int ncols_y, const int stride_col_dst,
+        const uint3 nti, const int ntj) {
+#ifdef GGML_CUDA_MMQ_MOE_AVAILABLE
+    constexpr int NST     = MMQ_MOE_NSTAGES;
+    constexpr int I_dst   = has_fusion ? MMQ_MOE_I/2 : MMQ_MOE_I;
+    constexpr int NH      = MMQ_MOE_K/128;
+    constexpr int STAGE_W = mmq_moe_stage_nbytes(J)/4;
+    constexpr int NJ      = J/8; // column groups
+    constexpr int Y_W     = sizeof(block_q8_1_mmq)/4;
+    static_assert(NH == 2, "bad K");
+
+    extern __shared__ int smem[];
+    int4 * tinfo  = (int4 *) smem;    // NST x {it, -, col_low, col_high}, it < 0: no more tiles
+    int  * ids_sh = smem + 4*NST;     // NST x J ids_dst
+    int  * stages = ids_sh + NST*J;   // NST x src1 of one K step
+
+    const int tid  = threadIdx.y*WARP_SIZE + threadIdx.x;
+    const int lane = threadIdx.x;
+    const int lr   = lane/4;
+    const int lc   = lane%4;
+    const unsigned int smem_stages = ggml_cuda_cvta_generic_to_shared(stages);
+    const unsigned int smem_ids    = ggml_cuda_cvta_generic_to_shared(ids_sh);
+    const int64_t y_stride = (int64_t) ncols_y*sizeof(block_q8_1_mmq); // per 128 values
+    const int64_t x_stride_group = (int64_t) nsteps*MMQ_MOE_ROWS*mmq_moe_nbytes_block(type); // 8 rows
+
+    // Producer: K step p_k of a tile, ring slot p_s, tile slot p_q. Every warp runs it.
+    ggml_cuda_mm_id_tile_iter tiles(tile_spec, ntj, nti, blockIdx.x);
+    int p_k = 0, p_s = 0, p_q = 0;
+
+    const char * xp[2] = {};
+    const char * yp    = nullptr;
+    mmq_moe_lane<type> nx[2];
+
+    auto begin_tile = [&]() {
+        if (!tiles.done) {
+            const int col_low = tiles.spec.y, col_high = tiles.spec.z;
+            const char * x0  = x + ((int64_t) tiles.spec.x*ngroups_channel + tiles.spec.w*(I_dst/8))*x_stride_group;
+            const char * x0g = has_fusion ? x_gate + (x0 - x) : nullptr;
+            xp[0] = x0 + (has_fusion ? 1 : 2)*(int) threadIdx.y*x_stride_group;
+            xp[1] = has_fusion ? x0g + (int) threadIdx.y*x_stride_group : xp[0] + x_stride_group;
+            yp    = (const char *) y + (int64_t) col_low*sizeof(block_q8_1_mmq);
+            if (tid == 0) {
+                tinfo[p_q] = make_int4(tiles.spec.w, 0, col_low, col_high);
+            }
+            if (tid < J && col_low + tid < col_high) {
+                cp_async_ca_4(smem_ids + 4*(p_q*J + tid), ids_dst + col_low + tid);
+            }
+            // Prefetch the contiguous weights of the tile into L2.
+            if (tid == 0 || (has_fusion && tid == WARP_SIZE)) {
+                cp_async_bulk_prefetch_l2(has_fusion && tid == WARP_SIZE ? x0g : x0, (I_dst/8)*x_stride_group);
+            }
+        } else if (tid == 0) {
+            tinfo[p_q] = make_int4(-1, 0, 0, 0);
+        }
+    };
+    // Start the loads of K step p_k, then advance.
+    auto load_next = [&]() {
+        nx[0].load(xp[0], p_k, nsteps);
+        nx[1].load(xp[1], p_k, nsteps);
+        ggml_cuda_mmq_moe_load_y_async<J, GGML_CUDA_MMQ_MOE_NTHREADS>(smem_stages + p_s*(STAGE_W*4), yp + NH*p_k*y_stride, y_stride);
+        p_s = p_s == NST - 1 ? 0 : p_s + 1;
+        if (++p_k < nsteps) {
+            return;
+        }
+        p_k = 0;
+        p_q = p_q == NST - 1 ? 0 : p_q + 1;
+        tiles.next(gridDim.x);
+        begin_tile();
+    };
+
+    begin_tile();
+    if (!tiles.done) {
+        load_next();
+    }
+    cp_async_commit_group();
+
+    // Consumer: K step c_k, tile slot c_q, ring slot c_s.
+    int   c_k = 0, c_s = 0, c_q = 0;
+    int4  c_info = make_int4(0, 0, 0, 0);
+    tile<16, 8, float> sum[NJ];   // [column group]: rows r of group 0 and 1 x columns 2*c and 2*c + 1
+    tile<16, 8, half2> mins;      // the mins of two steps
+    tile<8,  8, half2> ysums[NJ]; // the sums of src1 of two steps
+
+    while (true) {
+        cp_async_wait_group<NST - 2>();
+        __syncthreads(); // stage c_s is visible, all warps are done with the previous stage and write-back
+
+        if (c_k == 0) {
+            c_info = tinfo[c_q];
+            if (c_info.x < 0) {
+                break;
+            }
+        }
+        const mmq_moe_lane<type> cur[2] = { nx[0], nx[1] };
+        if (!tiles.done) {
+            load_next();
+        }
+        cp_async_commit_group();
+
+        const int * ys = stages + c_s*STAGE_W; // [NH][J][Y_W]
+        c_s = c_s == NST - 1 ? 0 : c_s + 1;
+        const int nj = (c_info.w - c_info.z + 7)/8; // column groups with data
+
+        float dA[2][8];
+        cur[0].scales(dA[0]);
+        cur[1].scales(dA[1]);
+
+        // Mins: the products of the 16 mins of 512 values and the sums of src1 are one FP16 MMA.
+        {
+            const bool second = c_k % 2 == 1;
+            const bool flush  = second || c_k == nsteps - 1;
+            if (second) {
+                mins.x[2] = cur[0].mins();
+                mins.x[3] = cur[1].mins();
+            } else {
+                mins.x[0] = cur[0].mins();
+                mins.x[1] = cur[1].mins();
+                mins.x[2] = mins.x[3] = make_half2(0.0f, 0.0f);
+            }
+#pragma unroll
+            for (int jg = 0; jg < NJ; ++jg) {
+                if (jg >= nj) {
+                    break;
+                }
+                const int2  s2 = *(const int2 *) (ys + (lc/2)*(J*Y_W) + (jg*8 + lr)*Y_W + (lc % 2)*2);
+                const half2 sB = make_half2(((const half2 *) &s2)[0].y, ((const half2 *) &s2)[1].y);
+                if (second) {
+                    ysums[jg].x[1] = sB;
+                } else {
+                    ysums[jg].x[0] = sB;
+                    ysums[jg].x[1] = make_half2(0.0f, 0.0f);
+                }
+                if (flush) {
+                    mma(sum[jg], mins, ysums[jg]);
+                }
+            }
+        }
+
+#pragma unroll
+        for (int h = 0; h < NH; ++h) {
+            tile<16, 8, int> A[4]; // [sub-block 4*h + t]
+#pragma unroll
+            for (int g = 0; g < 2; ++g) {
+#pragma unroll
+                for (int t = 0; t < 4; ++t) {
+                    const int2 q = cur[g].values(h, t);
+                    A[t].x[g + 0] = q.x;
+                    A[t].x[g + 2] = q.y;
+                }
+            }
+#pragma unroll
+            for (int jg = 0; jg < NJ; ++jg) {
+                if (jg >= nj) {
+                    break;
+                }
+                const int * yj = ys + h*(J*Y_W) + jg*8*Y_W;
+                const int4 ds0 = *(const int4 *) (yj + (2*lc + 0)*Y_W);
+                const int4 ds1 = *(const int4 *) (yj + (2*lc + 1)*Y_W);
+#pragma unroll
+                for (int t = 0; t < 4; ++t) {
+                    const int2 b2 = *(const int2 *) (yj + lr*Y_W + 4 + 8*t + 2*lc);
+                    tile<8, 8, int> B;
+                    B.x[0] = b2.x;
+                    B.x[1] = b2.y;
+                    const int  i0 = t == 0 ? ds0.x : t == 1 ? ds0.y : t == 2 ? ds0.z : ds0.w;
+                    const int  i1 = t == 0 ? ds1.x : t == 1 ? ds1.y : t == 2 ? ds1.z : ds1.w;
+                    const float dB[2] = { __low2float(*(const half2 *) &i0), __low2float(*(const half2 *) &i1) };
+                    // |C| < 2^22: accumulate on the bits of 1.5*2^23 and subtract it, faster than int -> float conversions
+                    tile<16, 8, int> C;
+#pragma unroll
+                    for (int l = 0; l < 4; ++l) {
+                        C.x[l] = 0x4B400000;
+                    }
+                    mma(C, A[t], B);
+#pragma unroll
+                    for (int l = 0; l < 4; ++l) {
+                        sum[jg].x[l] += (__int_as_float(C.x[l]) - 12582912.0f)*(dA[l/2][4*h + t]*dB[l % 2]);
+                    }
+                }
+            }
+        }
+
+        if (++c_k == nsteps) {
+            const int ncols = c_info.w - c_info.z;
+#pragma unroll
+            for (int jg = 0; jg < NJ; ++jg) {
+#pragma unroll
+                for (int lj = 0; lj < 2; ++lj) {
+                    const int j = jg*8 + 2*lc + lj;
+                    if (j < ncols) {
+                        const int64_t i0 = (int64_t) ids_sh[c_q*J + j]*stride_col_dst + c_info.x*I_dst;
+                        if constexpr (has_fusion) {
+                            mmq_moe_store(dst, type_dst, i0 + threadIdx.y*8 + lr, ggml_cuda_op_glu_single(glu_op, sum[jg].x[2 + lj], sum[jg].x[lj], glu_limit));
+                        } else {
+                            mmq_moe_store(dst, type_dst, i0 + threadIdx.y*16 + 0 + lr, sum[jg].x[0 + lj]);
+                            mmq_moe_store(dst, type_dst, i0 + threadIdx.y*16 + 8 + lr, sum[jg].x[2 + lj]);
+                        }
+                    }
+                    sum[jg].x[0 + lj] = 0.0f;
+                    sum[jg].x[2 + lj] = 0.0f;
+                }
+            }
+            c_k = 0;
+            c_q = c_q == NST - 1 ? 0 : c_q + 1;
+        }
+    }
+#else
+    GGML_UNUSED_VARS(x, x_gate, y, ids_dst, tile_spec, dst, type_dst, glu_op, glu_limit, nsteps, ngroups_channel, ncols_y, stride_col_dst, nti, ntj);
+    NO_DEVICE_CODE;
+#endif // GGML_CUDA_MMQ_MOE_AVAILABLE
+}
+
+template <ggml_type type, bool has_fusion>
+static void launch_mmq_moe(const mmq_args & args, const int nsm, cudaStream_t stream) {
+    constexpr int J      = GGML_CUDA_MMQ_MOE_J;
+    constexpr int nbytes = mmq_moe_nbytes_shared(J);
+    const int64_t nti    = args.nrows_x/(has_fusion ? MMQ_MOE_I/2 : MMQ_MOE_I);
+    const int64_t ntiles = nti*args.ntj;
+    GGML_ASSERT(ntiles < INT_MAX/2);
+    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_moe<type, J, has_fusion>), nbytes);
+    mul_mat_q_moe<type, J, has_fusion><<<std::min<int64_t>(ntiles, nsm), dim3(WARP_SIZE, GGML_CUDA_MMQ_MOE_NTHREADS/WARP_SIZE, 1), nbytes, stream>>>
+        (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, args.type_dst,
+         args.fusion.glu_op, args.fusion.glu_limit, (int) args.ncols_x/MMQ_MOE_K, (int) args.nrows_x/MMQ_MOE_ROWS,
+         (int) args.ncols_y, (int) args.nrows_dst, init_fastdiv_values(nti), (int) args.ntj);
+    CUDA_CHECK(cudaGetLastError());
+}
+
+template <ggml_type type>
+static void launch_mmq_moe(const mmq_args & args, const int nsm, cudaStream_t stream) {
+    if (args.fusion.gate) {
+        launch_mmq_moe<type, true>(args, nsm, stream);
+    } else {
+        launch_mmq_moe<type, false>(args, nsm, stream);
+    }
+}
+
+void ggml_cuda_launch_mmq_moe(const mmq_args & args, const int nsm, cudaStream_t stream) {
+    GGML_ASSERT(args.J_best == GGML_CUDA_MMQ_MOE_J);
+    GGML_ASSERT(args.ids_dst && args.tile_spec);
+    switch (args.type_x) {
+        case GGML_TYPE_Q4_K: launch_mmq_moe<GGML_TYPE_Q4_K>(args, nsm, stream); break;
+        case GGML_TYPE_Q5_K: launch_mmq_moe<GGML_TYPE_Q5_K>(args, nsm, stream); break;
+        default:
+            GGML_ABORT("fatal error");
+    }
+}
+
+bool ggml_cuda_should_use_mmq_moe(const ggml_tensor * src0, const ggml_tensor * gate, const ggml_tensor * src1, const ggml_tensor * ids, const int device) {
+    const ggml_cuda_device_info::cuda_device_info & info = ggml_cuda_info().devices[device];
+    if (!ids || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K) || !ampere_mma_available(info.cc)) {
+        return false;
+    }
+    const bool is_gb10 = info.cc == GGML_CUDA_CC_GB10;
+    if (info.type == GGML_BACKEND_DEVICE_TYPE_IGPU && !is_gb10) {
+        return false; // TODO: not tested on Orin and Thor
+    }
+
+    // Two K steps or more: with one the producer would overwrite the tile slot that the consumer still uses.
+    if (src0->ne[0] % MMQ_MOE_K != 0 || src0->ne[0] < 2*MMQ_MOE_K || src0->ne[1] % MMQ_MOE_I != 0 || src0->ne[3] != 1 || src1->ne[3] != 1) {
+        return false;
+    }
+    for (const ggml_tensor * x : { src0, gate }) {
+        if (x && (x->type != src0->type || !ggml_are_same_shape(x, src0) || !ggml_is_contiguous(x) || (uintptr_t) x->data % 16 != 0)) {
+            return false;
+        }
+    }
+
+    // Few-row MMQ is faster up to 24 tokens. The other limits are measured.
+    const bool    is_q5_K   = src0->type == GGML_TYPE_Q5_K;
+    const int64_t n_tokens  = src1->ne[2];
+    const int64_t n_experts = src0->ne[2];
+    const int64_t n_rows_y  = n_tokens*ids->ne[0];
+    if (n_tokens <= 24) {
+        return false;
+    }
+    if (info.cc < GGML_CUDA_CC_ADA_LOVELACE || is_gb10) {
+        // The L2 of these is small. MMQ has tiles of up to 128 columns, this kernel has to load the weights of an expert more often.
+        if (src0->nb[2] > 16*1024*1024) {
+            return false;
+        }
+    } else {
+        // Discrete Ada needs some tokens per expert and Blackwell also enough tokens, for Q5_K more of both than for Q4_K.
+        // Above 512 tokens per expert MMQ is about as fast on Ada, and faster with large experts.
+        const bool is_blackwell = info.cc >= GGML_CUDA_CC_BLACKWELL;
+        if (n_rows_y < (is_q5_K ? 6 : 2)*n_experts || (is_blackwell && n_tokens < (is_q5_K ? 128 : 64)) ||
+                (!is_blackwell && n_rows_y > 512*n_experts)) {
+            return false;
+        }
+    }
+
+    const int64_t nti = src0->ne[1]/(gate ? MMQ_MOE_I/2 : MMQ_MOE_I);
+    return nti*ggml_cuda_mm_ids_n_tiles(n_experts, n_rows_y, GGML_CUDA_MMQ_MOE_J) < INT_MAX/2 &&
+        (size_t) mmq_moe_nbytes_shared(GGML_CUDA_MMQ_MOE_J) <= info.smpbo;
+}
+
+#else
+
+bool ggml_cuda_should_use_mmq_moe(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
+    return false;
+}
+
+void ggml_cuda_launch_mmq_moe(const mmq_args &, int, cudaStream_t) {
+    GGML_ABORT("the MoE MMQ kernel is only supported with CUDA");
+}
+
+#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
diff --git src/ggml-cuda/mmq-moe.cuh src/ggml-cuda/mmq-moe.cuh
new file mode 100644
index 00000000..6881af98
--- /dev/null
+++ src/ggml-cuda/mmq-moe.cuh
@@ -0,0 +1,17 @@
+#pragma once
+
+#include "common-context.cuh"
+#include "mmq-config.cuh"
+
+// MMQ kernel for the Q4_K and Q5_K experts of MUL_MAT_ID, with an optional fused gate and GLU.
+
+// Tile width. The kernel only works on the columns with data, so one width is enough.
+static constexpr int GGML_CUDA_MMQ_MOE_J = 64;
+// Threads per block, each warp has 16 weight rows and all columns of a tile.
+static constexpr int GGML_CUDA_MMQ_MOE_NTHREADS = 256;
+
+// Whether MMQ uses this kernel for the weights src0, gate: the weights of the fused gate or nullptr.
+bool ggml_cuda_should_use_mmq_moe(const ggml_tensor * src0, const ggml_tensor * gate, const ggml_tensor * src1, const ggml_tensor * ids, int device);
+
+// The src1 rows, ids_dst and tile_spec are the ones of the regular MMQ with the tile width GGML_CUDA_MMQ_MOE_J.
+void ggml_cuda_launch_mmq_moe(const mmq_args & args, int nsm, cudaStream_t stream);
diff --git src/ggml-cuda/mmq-vec-dot.cuh src/ggml-cuda/mmq-vec-dot.cuh
index 8389a558..c2b97c75 100644
--- src/ggml-cuda/mmq-vec-dot.cuh
+++ src/ggml-cuda/mmq-vec-dot.cuh
@@ -508,19 +508,10 @@ template <ggml_type type, int J, bool fallback> static __device__ __forceinline_
                 }
 
                 const int k0 = k00 + k01;
-                const half2 dm = x_dm[i*sram_stride  + k0/QI8_1];
-                const half2 ds = y_ds[j*MMQ_TILE_Y_K + k01/QI8_1];
-#ifdef FAST_FP16_AVAILABLE
-                const float2 tmp = __half22float2(__hmul2(dm, ds));
-                const float d8d8 = tmp.x;
-                const float m8s8 = tmp.y;
-#else
-                const float2 dmf = __half22float2(dm);
-                const float2 dsf = __half22float2(ds);
-                const float d8d8 = dmf.x * dsf.x;
-                const float m8s8 = dmf.y * dsf.y;
-#endif // FAST_FP16_AVAILABLE
-                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi*d8d8 + m8s8;
+                // The scales of K-quants are small, their product with the src1 scales can be a subnormal FP16 number: multiply in FP32.
+                const float2 dm = __half22float2(x_dm[i*sram_stride  + k0/QI8_1]);
+                const float2 ds = __half22float2(y_ds[j*MMQ_TILE_Y_K + k01/QI8_1]);
+                sum[j0/nwarps*I/warp_size + i0/warp_size] += sumi*(dm.x*ds.x) + dm.y*ds.y;
             }
         }
     }
diff --git src/ggml-cuda/mmq.cu src/ggml-cuda/mmq.cu
index 31397b54..fac1d4e3 100644
--- src/ggml-cuda/mmq.cu
+++ src/ggml-cuda/mmq.cu
@@ -3,6 +3,7 @@
 #include "mmq-config.cuh"
 #include "quantize.cuh"
 #include "mmid.cuh"
+#include "mmq-moe.cuh"
 
 #include <climits>
 #include <cstdint>
@@ -257,10 +258,15 @@ void ggml_cuda_mul_mat_q(
     const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
     const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;
 
+    const bool use_mmq_moe = !fusion_device.x_scale && ggml_cuda_should_use_mmq_moe(src0, gate, src1, ids, id);
+
     int J_best        = 0;
     int nthreads_best = 0;
     int nstages_best  = 0;
-    {
+    if (use_mmq_moe) {
+        J_best        = GGML_CUDA_MMQ_MOE_J;
+        nthreads_best = GGML_CUDA_MMQ_MOE_NTHREADS;
+    } else {
         int64_t ncols_opt = ne11;
         if (ids) {
             const int64_t n_expert_used = ids->ne[0];
@@ -430,6 +436,10 @@ void ggml_cuda_mul_mat_q(
         ne03, ne13, s03, s13, s3,
         ntj, J_best, fusion_device, nstages_best};
 
+    if (use_mmq_moe) {
+        ggml_cuda_launch_mmq_moe(args, ggml_cuda_info().devices[id].nsm, stream);
+        return;
+    }
     ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
 }
 
diff --git src/ggml-cuda/mmq.cuh src/ggml-cuda/mmq.cuh
index 905c319e..1ded7f2b 100644
--- src/ggml-cuda/mmq.cuh
+++ src/ggml-cuda/mmq.cuh
@@ -7,6 +7,7 @@
 #include "convert.cuh"
 #include "cp-async.cuh"
 #include "mmq-config.cuh"
+#include "mmq-moe-common.cuh"
 #include "unary.cuh"
 
 #include <climits>
@@ -240,8 +241,6 @@ static __device__ __forceinline__ void ggml_cuda_mmq_kq_pipe_load(
     constexpr int CP_B     = ggml_cuda_mmq_kq_pipe_copy_nbytes(type);
     constexpr int X_CHUNKS = GGML_CUDA_MMQ_KQ_PIPE_I*(ROW_B/CP_B);
     constexpr int X_ITERS  = (X_CHUNKS + 255)/256;
-    constexpr int Y_HALF   = J*(int) sizeof(block_q8_1_mmq)/16; // 16 B chunks per half
-    constexpr int Y_ITERS  = (2*Y_HALF + 255)/256;
     const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
 #pragma unroll
     for (int it = 0; it < X_ITERS; ++it) {
@@ -253,15 +252,7 @@ static __device__ __forceinline__ void ggml_cuda_mmq_kq_pipe_load(
             }
         }
     }
-    const unsigned int dst_y = dst_stage + GGML_CUDA_MMQ_KQ_PIPE_I*ROW_B;
-#pragma unroll
-    for (int it = 0; it < Y_ITERS; ++it) {
-        const int c = tid + it*256;
-        if ((2*Y_HALF) % 256 == 0 || c < 2*Y_HALF) {
-            const int h = c >= Y_HALF;
-            cp_async_cg_16<0>(dst_y + 16*c, y_src + h*y_stride_half + 16*(c - h*Y_HALF));
-        }
-    }
+    ggml_cuda_mmq_moe_load_y_async<J, 256>(dst_stage + GGML_CUDA_MMQ_KQ_PIPE_I*ROW_B, y_src, y_stride_half);
 }
 
 // Block b runs tiles b, b + gridDim.x, ... so neighbouring blocks share expert weights in L2.
@@ -302,56 +293,13 @@ static __global__ void mul_mat_q_kq_pipe_moe(
     int  * tile_x = ids_sh + NST*J;
     int  * stages = tile_x + TILE_X_W;
 
-    const int tid  = threadIdx.y*WARP_SIZE + threadIdx.x;
-    const int lane = threadIdx.x;
+    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
     const unsigned int smem_stages = ggml_cuda_cvta_generic_to_shared(stages);
     const unsigned int smem_ids    = ggml_cuda_cvta_generic_to_shared(ids_sh);
     const int64_t y_stride_half = (int64_t) ncols_y*sizeof(block_q8_1_mmq);
 
-    // Producer state: tile p_u, K step p_k, ring slot p_s, tile slot p_q. Every warp runs it.
-    int  p_u    = blockIdx.x;
-    int  p_m    = -1;
-    int  p_jt   = -1;
-    bool p_done = false;
-    int4 p_spec = make_int4(0, 0, 0, 0);
-    int4 la_spec;
-    auto window = [&]() {
-        const int jt = p_jt + 1 + lane;
-        la_spec = jt < ntj ? *((const int4 *) tile_spec + jt) : make_int4(0, 0, 0, 0);
-    };
-    // Find the tile_spec entry of tile p_u.
-    auto next_tile = [&]() {
-        const uint2 dm = fast_div_modulo(p_u, nti);
-        int delta = dm.x - p_m; // >= 0 non-empty entries to skip
-        if (delta > 0) {
-            while (true) {
-                const bool         nonempty = la_spec.y < la_spec.z;
-                const unsigned int mask     = __ballot_sync(0xFFFFFFFF, nonempty);
-                const int          n        = __popc(mask);
-                if (n >= delta) {
-                    const unsigned int hit = __ballot_sync(0xFFFFFFFF, nonempty && __popc(mask & ((1u << lane) - 1)) == delta - 1);
-                    const int k = __ffs(hit) - 1;
-                    p_spec.x = __shfl_sync(0xFFFFFFFF, la_spec.x, k);
-                    p_spec.y = __shfl_sync(0xFFFFFFFF, la_spec.y, k);
-                    p_spec.z = __shfl_sync(0xFFFFFFFF, la_spec.z, k);
-                    p_jt += k + 1;
-                    break;
-                }
-                if (p_jt + WARP_SIZE >= ntj - 1) {
-                    p_done = true; // the window reached the end of tile_spec
-                    return;
-                }
-                delta -= n;
-                p_jt  += WARP_SIZE;
-                window();
-            }
-            p_m = dm.x;
-            window();
-        }
-        p_spec.w = dm.y;
-    };
-    window();
-    next_tile();
+    // Producer state: K step p_k of a tile, ring slot p_s, tile slot p_q. Every warp runs it.
+    ggml_cuda_mm_id_tile_iter tiles(tile_spec, ntj, nti, blockIdx.x);
     int p_k = 0, p_s = 0, p_q = 0;
 
     // Per thread copies of the x part of a stage.
@@ -364,10 +312,10 @@ static __global__ void mul_mat_q_kq_pipe_moe(
     }
     const char * y_src = nullptr;
 
-    // Start loading tile p_u.
+    // Start loading a tile.
     auto begin_tile = [&]() {
-        if (!p_done) {
-            const int it = p_spec.w, expert = p_spec.x, col_low = p_spec.y, col_high = p_spec.z;
+        if (!tiles.done) {
+            const int it = tiles.spec.w, expert = tiles.spec.x, col_low = tiles.spec.y, col_high = tiles.spec.z;
             const int offset_x = expert*stride_expert_x + it*I_dst*stride_row_x; // in blocks
 #pragma unroll
             for (int k = 0; k < X_ITERS; ++k) {
@@ -398,7 +346,7 @@ static __global__ void mul_mat_q_kq_pipe_moe(
             tinfo[p_q] = make_int4(-1, 0, 0, 0);
         }
     };
-    // Load K step p_k of tile p_u, then advance.
+    // Load K step p_k, then advance.
     auto load_next = [&]() {
         ggml_cuda_mmq_kq_pipe_load<type, J>(smem_stages + p_s*(STAGE_W*4), x_src, x_dst, p_k*ROW_B,
             y_src + 2*p_k*y_stride_half, y_stride_half);
@@ -408,15 +356,14 @@ static __global__ void mul_mat_q_kq_pipe_moe(
         }
         p_k = 0;
         p_q = p_q == NST - 1 ? 0 : p_q + 1;
-        p_u += gridDim.x;
-        next_tile();
+        tiles.next(gridDim.x);
         begin_tile();
     };
 
     begin_tile();
 #pragma unroll 1
     for (int s = 0; s < NST - 1; ++s) {
-        if (!p_done) {
+        if (!tiles.done) {
             load_next();
         }
         cp_async_commit_group();
@@ -439,7 +386,7 @@ static __global__ void mul_mat_q_kq_pipe_moe(
             }
         }
 
-        if (!p_done) {
+        if (!tiles.done) {
             load_next();
         }
         cp_async_commit_group();
diff --git src/ggml-opencl/cl-common.h src/ggml-opencl/cl-common.h
index 91b992c4..b66f3e36 100644
--- src/ggml-opencl/cl-common.h
+++ src/ggml-opencl/cl-common.h
@@ -352,6 +352,7 @@ struct ggml_opencl_fa_kernels {
     std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1_vec_mq_split_g8;
     // Cluster-parallel q8_0 decode
     std::map<std::pair<int, int>, cl_kernel> f32_q8_0_q1_vec_mq_split_c8;
+    std::map<std::pair<int, int>, cl_kernel> f32_q8_0_mq_decode_g2;  // GQA 2, one work-group per Q head
     std::map<std::pair<int, int>, cl_kernel> f32_q8_0;               // prefill (baseline)
     std::map<std::pair<int, int>, cl_kernel> f32_q8_0_split;         // N_SPLIT>1 variant
     std::map<std::pair<int, int>, int>       f32_q8_0_split_wg_size;        // wg_size = bm*n_split
@@ -367,6 +368,7 @@ struct ggml_opencl_fa_kernels {
     // Cluster-parallel q4_0 decode
     std::map<std::pair<int, int>, cl_kernel> f32_q4_0_q1_vec_mq_split_g8_c8;
     std::map<std::pair<int, int>, cl_kernel> f32_q4_0_q1_vec_mq_split_c8;
+    std::map<std::pair<int, int>, cl_kernel> f32_q4_0_mq_decode_g2;  // GQA 2, one work-group per Q head
     std::map<std::pair<int, int>, cl_kernel> f32_q4_0;
     std::map<std::pair<int, int>, cl_kernel> f32_q4_0_split;
     std::map<std::pair<int, int>, int>       f32_q4_0_split_wg_size;
diff --git src/ggml-opencl/kernels/embed_kernel.py src/ggml-opencl/kernels/embed_kernel.py
index b5d1d724..24357204 100644
--- src/ggml-opencl/kernels/embed_kernel.py
+++ src/ggml-opencl/kernels/embed_kernel.py
@@ -12,8 +12,8 @@ def main():
         logger.info("Usage: python embed_kernel.py <input_file> <output_file>")
         sys.exit(1)
 
-    ifile = open(sys.argv[1], "r")
-    ofile = open(sys.argv[2], "w")
+    ifile = open(sys.argv[1], "r", encoding="utf-8")
+    ofile = open(sys.argv[2], "w", encoding="utf-8")
 
     for i in ifile:
         ofile.write('R"({})"\n'.format(i))
diff --git src/ggml-opencl/kernels/flash_attn_f32_q4_0.cl src/ggml-opencl/kernels/flash_attn_f32_q4_0.cl
index 4e332f2e..ac3d27af 100644
--- src/ggml-opencl/kernels/flash_attn_f32_q4_0.cl
+++ src/ggml-opencl/kernels/flash_attn_f32_q4_0.cl
@@ -854,6 +854,9 @@ __kernel void flash_attn_f32_q4_0_q1_split(
 #define WG_SIZE             BLOCK_M
 #endif
 
+#ifndef FA_HEAD_SUB
+#define FA_HEAD_SUB 1
+#endif
 #ifndef MQ_GQA
 #define MQ_GQA 4
 #endif
@@ -1228,8 +1231,10 @@ __kernel void flash_attn_f32_q4_0_q1_vec_mq_split_c8(
     const int split_idx        = split_q_idx % n_splits;
     const int q_idx            = split_q_idx / n_splits;
 
-    const int batch_idx   = kvhead_batch_idx / n_head_kv;
-    const int head_kv_idx = kvhead_batch_idx % n_head_kv;
+    const int hgroups     = n_head_kv * FA_HEAD_SUB;
+    const int batch_idx   = kvhead_batch_idx / hgroups;
+    const int hg          = kvhead_batch_idx % hgroups;
+    const int head_kv_idx = hg / FA_HEAD_SUB;
 
     const int kv_start = split_idx * kv_per_split;
     const int kv_end   = min(kv_start + kv_per_split, n_kv);
@@ -1240,7 +1245,7 @@ __kernel void flash_attn_f32_q4_0_q1_vec_mq_split_c8(
         if (tid == 0) {
             #pragma unroll
             for (int h = 0; h < MQ_GQA; ++h) {
-                const int head_idx = head_kv_idx * MQ_GQA + h;
+                const int head_idx = hg * MQ_GQA + h;
                 const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                        * n_splits + split_idx);
                 global float * rec = partial_void + rec_idx * record_stride;
@@ -1260,7 +1265,7 @@ __kernel void flash_attn_f32_q4_0_q1_vec_mq_split_c8(
     for (int i = tid; i < MQ_GQA * DK_VEC; i += MQ_SPLIT_WG_SIZE_Q4) {
         const int h        = i / DK_VEC;
         const int k        = i % DK_VEC;
-        const int head_idx = head_kv_idx * MQ_GQA + h;
+        const int head_idx = hg * MQ_GQA + h;
         const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
         const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
         q_shared[h * DK_VEC + k] = CONVERT_Q_ACC4(q_ptr[k]);
@@ -1292,7 +1297,7 @@ __kernel void flash_attn_f32_q4_0_q1_vec_mq_split_c8(
     float slope[MQ_GQA];
     #pragma unroll
     for (int h = 0; h < MQ_GQA; ++h) {
-        slope[h] = get_alibi_slope(max_bias, head_kv_idx * MQ_GQA + h, n_head_log2, m0, m1);
+        slope[h] = get_alibi_slope(max_bias, hg * MQ_GQA + h, n_head_log2, m0, m1);
     }
 
     const global char * mask_base[MQ_GQA];
@@ -1303,7 +1308,7 @@ __kernel void flash_attn_f32_q4_0_q1_vec_mq_split_c8(
                                           (ulong) q_idx * mask_nb1;
         #pragma unroll
         for (int h = 0; h < MQ_GQA; ++h) {
-            const int head_idx      = head_kv_idx * MQ_GQA + h;
+            const int head_idx      = hg * MQ_GQA + h;
             const int mask_head_idx = head_idx % mask_ne2;
             mask_base[h] = mask_base_b + mask_head_idx * mask_nb2;
         }
@@ -1481,7 +1486,7 @@ __kernel void flash_attn_f32_q4_0_q1_vec_mq_split_c8(
         barrier(CLK_LOCAL_MEM_FENCE);
 
         if (sgid == 0) {
-            const int head_idx = head_kv_idx * MQ_GQA + h;
+            const int head_idx = hg * MQ_GQA + h;
 
             ACC_TYPE m_c = sg_m[h][0];
             #pragma unroll
diff --git src/ggml-opencl/kernels/flash_attn_f32_q8_0.cl src/ggml-opencl/kernels/flash_attn_f32_q8_0.cl
index 644773f4..b4fb1572 100644
--- src/ggml-opencl/kernels/flash_attn_f32_q8_0.cl
+++ src/ggml-opencl/kernels/flash_attn_f32_q8_0.cl
@@ -742,6 +742,9 @@ __kernel void flash_attn_f32_q8_0_q1_split(
 #define FA_V_STRATEGY 0
 #endif
 
+#ifndef FA_HEAD_SUB
+#define FA_HEAD_SUB 1
+#endif
 #ifndef MQ_GQA
 #define MQ_GQA 4
 #endif
@@ -1040,8 +1043,10 @@ __kernel void flash_attn_f32_q8_0_q1_vec_mq_split_c8(
     const int split_idx        = split_q_idx % n_splits;
     const int q_idx            = split_q_idx / n_splits;
 
-    const int batch_idx   = kvhead_batch_idx / n_head_kv;
-    const int head_kv_idx = kvhead_batch_idx % n_head_kv;
+    const int hgroups     = n_head_kv * FA_HEAD_SUB;
+    const int batch_idx   = kvhead_batch_idx / hgroups;
+    const int hg          = kvhead_batch_idx % hgroups;
+    const int head_kv_idx = hg / FA_HEAD_SUB;
 
     const int kv_start = split_idx * kv_per_split;
     const int kv_end   = min(kv_start + kv_per_split, n_kv);
@@ -1052,7 +1057,7 @@ __kernel void flash_attn_f32_q8_0_q1_vec_mq_split_c8(
         if (tid == 0) {
             #pragma unroll
             for (int h = 0; h < MQ_GQA; ++h) {
-                const int head_idx = head_kv_idx * MQ_GQA + h;
+                const int head_idx = hg * MQ_GQA + h;
                 const ulong rec_idx = ((((ulong) batch_idx * n_head + head_idx) * n_q + q_idx)
                                        * n_splits + split_idx);
                 global float * rec = partial_void + rec_idx * record_stride;
@@ -1072,7 +1077,7 @@ __kernel void flash_attn_f32_q8_0_q1_vec_mq_split_c8(
     for (int i = tid; i < MQ_GQA * DK_VEC; i += MQ_SPLIT_WG_SIZE_Q8) {
         const int h        = i / DK_VEC;
         const int k        = i % DK_VEC;
-        const int head_idx = head_kv_idx * MQ_GQA + h;
+        const int head_idx = hg * MQ_GQA + h;
         const ulong q_row_offset = batch_idx * q_nb3 + head_idx * q_nb2 + (ulong) q_idx * q_nb1;
         const global Q_DATA_TYPE4 * q_ptr = (const global Q_DATA_TYPE4 *) (q_base + q_row_offset);
         q_shared[h * DK_VEC + k] = CONVERT_Q_ACC4(q_ptr[k]);
@@ -1082,7 +1087,7 @@ __kernel void flash_attn_f32_q8_0_q1_vec_mq_split_c8(
     float slope[MQ_GQA];
     #pragma unroll
     for (int h = 0; h < MQ_GQA; ++h) {
-        slope[h] = get_alibi_slope(max_bias, head_kv_idx * MQ_GQA + h, n_head_log2, m0, m1);
+        slope[h] = get_alibi_slope(max_bias, hg * MQ_GQA + h, n_head_log2, m0, m1);
     }
 
     const global char * mask_base[MQ_GQA];
@@ -1093,7 +1098,7 @@ __kernel void flash_attn_f32_q8_0_q1_vec_mq_split_c8(
                                           (ulong) q_idx * mask_nb1;
         #pragma unroll
         for (int h = 0; h < MQ_GQA; ++h) {
-            const int head_idx      = head_kv_idx * MQ_GQA + h;
+            const int head_idx      = hg * MQ_GQA + h;
             const int mask_head_idx = head_idx % mask_ne2;
             mask_base[h] = mask_base_b + mask_head_idx * mask_nb2;
         }
@@ -1246,7 +1251,7 @@ __kernel void flash_attn_f32_q8_0_q1_vec_mq_split_c8(
         barrier(CLK_LOCAL_MEM_FENCE);
 
         if (sgid == 0) {
-            const int head_idx = head_kv_idx * MQ_GQA + h;
+            const int head_idx = hg * MQ_GQA + h;
 
             ACC_TYPE m_c = sg_m[h][0];
             #pragma unroll
diff --git src/ggml-opencl/kernels/gemm_noshuffle_q4_0_f32.cl src/ggml-opencl/kernels/gemm_noshuffle_q4_0_f32.cl
index 15937804..3c6b324b 100644
--- src/ggml-opencl/kernels/gemm_noshuffle_q4_0_f32.cl
+++ src/ggml-opencl/kernels/gemm_noshuffle_q4_0_f32.cl
@@ -22,11 +22,13 @@ kernel void kernel_gemm_noshuffle_q4_0_f32(
         global const half  * src0_d,        // A scales
         __read_only image1d_buffer_t src1,  // B (1d image)
         global float * dst,                 // C
+        ulong offsetd,                      // dst byte offset
         int m,                              // M
         int n,                              // N with padding
         int k,                              // K
         int n_no_padding                    // N without padding
 ) {
+    dst = (global float *)((global char *)dst + offsetd);
 
     int m_4 = m >> 2;
     int n_4 = n >> 2;
diff --git src/ggml-opencl/ops/flash_attn.cpp src/ggml-opencl/ops/flash_attn.cpp
index d35812c6..56d933d0 100644
--- src/ggml-opencl/ops/flash_attn.cpp
+++ src/ggml-opencl/ops/flash_attn.cpp
@@ -817,6 +817,46 @@ static void ggml_opencl_ensure_fa_f32_f16_mq_decode(ggml_backend_opencl_context
     }
 }
 
+// q8_0 / q4_0 K/V, GQA 2 at head size 128: same launch shape as the f16 kernel above.
+// Registers nullptr when the kernel cannot be used, so that it is tried only once.
+static void ggml_opencl_ensure_fa_quant_mq_decode_g2(ggml_backend_opencl_context * backend_ctx, int dk, int dv, bool is_q8_0) {
+    auto & kernels = is_q8_0 ? backend_ctx->fa.f32_q8_0_mq_decode_g2 : backend_ctx->fa.f32_q4_0_mq_decode_g2;
+    if (kernels.count({dk, dv}) > 0 || backend_ctx->kernel_compile_opts.empty()) {
+        return;
+    }
+    kernels[{dk, dv}] = nullptr;
+    const ggml_opencl_fa_dim * cfg = nullptr;
+    for (const auto & d : g_opencl_fa_dims) {
+        if (d.dk == dk && d.dv == dv) {
+            cfg = &d;
+            break;
+        }
+    }
+    if (cfg == nullptr) {
+        return;
+    }
+
+    const ggml_opencl_fa_variant variant = is_q8_0 ? FA_VARIANT_Q8_0 : FA_VARIANT_Q4_0;
+    const char * kernel_name = is_q8_0 ? "flash_attn_f32_q8_0_q1_vec_mq_split_c8" : "flash_attn_f32_q4_0_q1_vec_mq_split_c8";
+    const std::string src  = ggml_opencl_fa_kernel_src(variant);
+    const std::string opts = ggml_opencl_fa_compile_opts(backend_ctx, cfg, variant) +
+                             (backend_ctx->has_qcom_subgroup_shuffle ? " -D cl_qcom_subgroup_shuffle=1"
+                                                                     : " -D cl_khr_subgroup_shuffle=1") +
+                             " -D MQ_GQA=1 -D FA_HEAD_SUB=2 -D MQ_NSG_SPLIT=2 -D FA_CL_C=16";
+    cl_program prog = ggml_opencl_fa_build_optional(backend_ctx, src.c_str(), opts, is_q8_0 ? "fa q8_0 mq decode" : "fa q4_0 mq decode");
+    if (!prog) {
+        return;
+    }
+    ggml_opencl_fa_wg_keep keep;
+    cl_int err;
+    cl_kernel kernel = clCreateKernel(prog, kernel_name, &err);
+    if (err == CL_SUCCESS) {
+        kernels[{dk, dv}] = ggml_opencl_fa_keep_if_fits(keep, backend_ctx, kernel, 128, kernel_name, dk, dv, src.c_str(), opts);
+    }
+    ggml_opencl_fa_cache_unused_program(backend_ctx, src.c_str(), opts, keep.kept, keep.stable);
+    clReleaseProgram(prog);
+}
+
 // DK=512 prefill BM-tile
 static bool ggml_opencl_ensure_fa_f32_f16_prefill_512(ggml_backend_opencl_context * backend_ctx, bool split) {
     const int dk = 512;
@@ -4516,11 +4556,15 @@ void ggml_cl_flash_attn(ggml_backend_t backend, const ggml_tensor * q, const ggm
                                 (d_head_q == 128 && mq_gqa == 16 && backend_ctx->has_subgroup_shuffle));
     const bool mq_decode_kernel = backend_ctx->gpu_family == ADRENO && is_mixed &&
                                   d_head_q == d_head_v && n_head_kv > 0 && n_head % n_head_kv == 0 &&
-                                  ((((d_head_q == 64 && mq_gqa == 8) || (d_head_q == 128 && (mq_gqa == 3 || mq_gqa == 4))) &&
+                                  ((((d_head_q == 64 && mq_gqa == 8) || (d_head_q == 128 && mq_gqa >= 2 && mq_gqa <= 4)) &&
                                     ggml_opencl_fa_use_c8(backend_ctx)) ||
                                    ((d_head_q == 256 || d_head_q == 512) && (mq_gqa == 4 || mq_gqa == 8)) ||
                                    mq_decode_x2e);
     const bool mq_decode_shape = mq_decode_kernel && n_q == 1;
+    const bool mq_decode_quant = backend_ctx->gpu_family == ADRENO && (is_q8_0 || is_q4_0) &&
+                                 d_head_q == 128 && d_head_v == 128 && mq_gqa == 2 && n_head % n_head_kv == 0 &&
+                                 ggml_opencl_fa_use_c8(backend_ctx) &&
+                                 (is_q8_0 || backend_ctx->has_integer_dot);  // the q4_0 kernel needs dp4a
 
     // Build the decode and fused prefill programs during warmup. Decomposed and WMM bin FA
     // decline some later prefill shapes (n_kv > 16384, sinks with n_q < 64), which would
@@ -4584,6 +4628,9 @@ void ggml_cl_flash_attn(ggml_backend_t backend, const ggml_tensor * q, const ggm
     } else {
         ggml_opencl_ensure_fa_variant(backend_ctx, d_head_q, d_head_v, FA_VARIANT_F32);
     }
+    if (mq_decode_quant) {
+        ggml_opencl_ensure_fa_quant_mq_decode_g2(backend_ctx, d_head_q, d_head_v, is_q8_0);
+    }
 
     const bool use_native_q8_0_q1 = is_q8_0 && n_q == 1 &&
                                     backend_ctx->fa.f32_q8_0_q1.count(dk_dv) > 0;
@@ -4885,7 +4932,7 @@ void ggml_cl_flash_attn(ggml_backend_t backend, const ggml_tensor * q, const ggm
         if (mq_enabled && mq_kv_ok && nq_in_vec_range && !is_causal &&
             backend_ctx->gpu_family != INTEL &&
             !use_local_tile &&
-            n_kv >= (mq_decode_shape ? 32 : FD_MIN_N_KV) &&
+            n_kv >= (mq_decode_shape || mq_decode_quant ? 32 : FD_MIN_N_KV) &&
             backend_ctx->fa.f32_merge.count(dk_dv) > 0) {
             if (mq_decode_shape && backend_ctx->fa.f32_f16_mq_decode.count(mq_decode_key) > 0) {
                 fd_k_split = backend_ctx->fa.f32_f16_mq_decode.at(mq_decode_key);
@@ -4898,6 +4945,16 @@ void ggml_cl_flash_attn(ggml_backend_t backend, const ggml_tensor * q, const ggm
                     fd_mq_wg = backend_ctx->fa.f32_f16_mq_decode_k_img_wg.at(mq_decode_key);
                     use_fa_k_img = true;
                 }
+            } else if (nq1_only && mq_decode_quant) {
+                const auto & mq_decode_g2 = is_q8_0 ? backend_ctx->fa.f32_q8_0_mq_decode_g2 : backend_ctx->fa.f32_q4_0_mq_decode_g2;
+                const auto it = mq_decode_g2.find(dk_dv);
+                if (it != mq_decode_g2.end() && it->second != nullptr) {
+                    fd_k_split = it->second;
+                    fd_mq_wg = 128;
+                    fd_head_sub = 2;
+                    use_fd_mq = true;
+                    use_fd_mq_decode = true;
+                }
             } else if (nq1_only && lmq_on && is_mixed && d_head_q == 128 && d_head_v == 128 &&
                 gqa_ratio_dispatch == 8 &&
                 backend_ctx->fa.f32_f16_q1_local_mq_split_g8.count(dk_dv) > 0) {
diff --git src/ggml-opencl/ops/mul_mat_adreno.cpp src/ggml-opencl/ops/mul_mat_adreno.cpp
index 408374ad..202ccb4f 100644
--- src/ggml-opencl/ops/mul_mat_adreno.cpp
+++ src/ggml-opencl/ops/mul_mat_adreno.cpp
@@ -6130,7 +6130,6 @@ void ggml_cl_mul_mat_q4_0_f32_adreno(ggml_backend_t backend, const ggml_tensor *
         cl_mem b_sub_buf_trans = nullptr;
         cl_mem b_img = nullptr;
         cl_mem b_img_trans = nullptr;
-        cl_mem d_sub_buf = nullptr;
 
         // subbuffer for activations
         region.origin = offset1;
@@ -6166,11 +6165,6 @@ void ggml_cl_mul_mat_q4_0_f32_adreno(ggml_backend_t backend, const ggml_tensor *
         img_desc.buffer = b_sub_buf_trans;
         CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));
 
-        // subbuffer for output
-        region.origin = extrad->offset; // Specify the starting offset (in bytes)
-        region.size = M * N * sizeof(float); // Specify the size of the sub-buffer
-        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, CL_MEM_WRITE_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
-
         // transpose activations
         int height_B = N/4;
         if (height_B == 0) {
@@ -6210,11 +6204,13 @@ void ggml_cl_mul_mat_q4_0_f32_adreno(ggml_backend_t backend, const ggml_tensor *
         CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_0->q));
         CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_0->d));
         CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img_trans));
-        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &d_sub_buf));
-        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_int),   &ne01));
-        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &padded_N));
-        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne00));
-        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne1));
+        // the parent buffer and an offset, not a sub-buffer: the A6x drops some stores to a dst sub-buffer
+        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
+        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
+        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &ne01));
+        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &padded_N));
+        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
+        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne1));
 
         size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
         size_t local_work_size[3] = {1, 128, 1};
@@ -6238,7 +6234,6 @@ void ggml_cl_mul_mat_q4_0_f32_adreno(ggml_backend_t backend, const ggml_tensor *
         CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
         CL_CHECK(clReleaseMemObject(b_img));
         CL_CHECK(clReleaseMemObject(b_img_trans));
-        CL_CHECK(clReleaseMemObject(d_sub_buf));
     }
 }
 
diff --git src/ggml-sycl/fattn-dpas.cpp src/ggml-sycl/fattn-dpas.cpp
index dac34fb7..f0d77936 100644
--- src/ggml-sycl/fattn-dpas.cpp
+++ src/ggml-sycl/fattn-dpas.cpp
@@ -238,10 +238,11 @@ struct fa_dpas_params {
 // LG: 256-register file (no spills at 32 rows, same occupancy). Q8: K/V are q8_0, else q4_0.
 // F16: K/V are plain f16 -- hf-hf DPAS both stages, no block unpacking (experimental GGML_SYCL_FA_DPAS_F16_KV arm).
 // KR: K/V rows are read through p.kv_rows; a separate variant so that the kernels without it are unchanged.
+// kv_len: per-slice end of a grouped list, only padding follows; or null. Only KR reads it. Not a member of p: shifting the fields of p slows down these kernels.
 // PIPE (ST 2, 16 rows): load each tile into registers one phase early, so the V loads overlap Q.K and the K loads overlap P.V.
 // PIPE P.V takes whole V blocks: the sub-groups of one block split its key groups and add their O at the end.
 template <int D, int NR16, int KG, int TC, int ST, bool LG, bool Q8, bool F16, bool KR, bool PIPE>
-static void fattn_dpas_kernel(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
+static void fattn_dpas_kernel(const fa_dpas_params p, const int32_t * kv_len, const int nkvh, const int ne03, dpct::queue_ptr stream) {
     constexpr int RMAX  = 16 * NR16;
     constexpr int RTMAX = RMAX / 8;                         // 8-row tiles in Q.K
     constexpr int TK    = 16 * KG;                          // keys per tile
@@ -354,7 +355,13 @@ static void fattn_dpas_kernel(const fa_dpas_params p, const int nkvh, const int
                 sycl::group_barrier(it.get_group());
 
                 const int    k_begin = split * p.chunk;
-                const int    k_end   = sycl::min(k_begin + p.chunk, p.ne11);
+                int          k_max   = p.ne11;
+                if constexpr (KR) {
+                    if (kv_len) {
+                        k_max = kv_len[seq];
+                    }
+                }
+                const int    k_end   = sycl::min(k_begin + p.chunk, k_max);
                 const char * Kh      = p.K + seq * p.nb13 + kvh * p.nb12;
                 const char * Vh      = p.V + seq * p.nb23 + kvh * p.nb22;
                 const sycl::half * mrow = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;
@@ -1005,12 +1012,33 @@ static void fattn_dpas_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst)
     p.meta  = meta.get();
 
     dpct::queue_ptr stream = ctx.stream();
+
+    // a grouped list holds the union of its queries' rows, then padding (row -1): stop the keys of each list at its last row
+    ggml_sycl_pool_alloc<int32_t> kv_len(ctx.pool());
+    if (kv_rows && ne01 > 1) {
+        const int32_t * rows = p.kv_rows;
+        int32_t *       len  = kv_len.alloc(ne03);
+        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ne03 * 256), sycl::range<1>(256)),
+                             [=](sycl::nd_item<1> it) {
+                                 const int64_t   s = it.get_group(0);
+                                 const int32_t * r = rows + s * ne11;
+                                 int             n = 0;
+                                 for (int e = it.get_local_id(0); e < ne11; e += 256) {
+                                     n = r[e] >= 0 ? e + 1 : n;
+                                 }
+                                 n = sycl::reduce_over_group(it.get_group(), n, sycl::maximum<int>());
+                                 if (it.get_local_id(0) == 0) {
+                                     len[s] = n;
+                                 }
+                             });
+    }
+
     auto launch = [&](auto lg) {
         constexpr bool LG = decltype(lg)::value;
         if (kv_rows) {
-            fattn_dpas_kernel<D, NR16, KG, TC, ST, LG, Q8, F16, true, PIPE>(p, nkvh, ne03, stream);
+            fattn_dpas_kernel<D, NR16, KG, TC, ST, LG, Q8, F16, true, PIPE>(p, kv_len.get(), nkvh, ne03, stream);
         } else {
-            fattn_dpas_kernel<D, NR16, KG, TC, ST, LG, Q8, F16, false, PIPE>(p, nkvh, ne03, stream);
+            fattn_dpas_kernel<D, NR16, KG, TC, ST, LG, Q8, F16, false, PIPE>(p, nullptr, nkvh, ne03, stream);
         }
     };
     if constexpr (DEC) {
diff --git src/ggml-vulkan/CMakeLists.txt src/ggml-vulkan/CMakeLists.txt
index eac1c0be..79d5fede 100644
--- src/ggml-vulkan/CMakeLists.txt
+++ src/ggml-vulkan/CMakeLists.txt
@@ -46,6 +46,7 @@ ggml_add_backend_library(ggml-vulkan
                          ggml-vulkan-buffers.cpp
                          ggml-vulkan-comm.cpp
                          ggml-vulkan-debug.cpp
+                         ggml-vulkan-internal-ops.cpp
                         )
 
 # hide symbols, so dlclosed duplicate copies cannot interpose them
diff --git src/ggml-vulkan/ggml-vulkan-codegen.cpp src/ggml-vulkan/ggml-vulkan-codegen.cpp
index f13384e9..c1bd6829 100644
--- src/ggml-vulkan/ggml-vulkan-codegen.cpp
+++ src/ggml-vulkan/ggml-vulkan-codegen.cpp
@@ -1412,7 +1412,7 @@ static vk_epilogue_anchor_info ggml_vk_epilogue_anchor(ggml_backend_vk_context *
         case GGML_OP_ROPE:
             return { f32_or_bf16 ? sizeof(vk_op_rope_push_constants) : 0, 5 };
         case GGML_OP_RMS_NORM:
-            return { f32_or_bf16 ? sizeof(vk_op_binary_push_constants) : 0, 4 };
+            return { f32_or_bf16 ? sizeof(vk_op_rms_norm_push_constants) : 0, 3 };
         case GGML_OP_SSM_CONV:
             return { f32_or_bf16 ? sizeof(vk_op_ssm_conv_push_constants) : 0, 4 };
         case GGML_OP_OUT_PROD:
@@ -1429,8 +1429,7 @@ static vk_epilogue_anchor_info ggml_vk_epilogue_anchor(ggml_backend_vk_context *
     }
 }
 
-// The node that computes a tensor's data: the tensor itself, or for a view, the node it views.
-static const ggml_tensor * ggml_vk_data_source(const ggml_tensor * t) {
+const ggml_tensor * ggml_vk_data_source(const ggml_tensor * t) {
     while (ggml_op_is_empty(t->op) && t->src[0]) {
         t = t->src[0];
     }
diff --git src/ggml-vulkan/ggml-vulkan-codegen.h src/ggml-vulkan/ggml-vulkan-codegen.h
index 2beec90e..cd20f003 100644
--- src/ggml-vulkan/ggml-vulkan-codegen.h
+++ src/ggml-vulkan/ggml-vulkan-codegen.h
@@ -258,6 +258,9 @@ std::string ggml_vk_codegen_describe(const ggml_tensor * anchor, const vk_epilog
 // The same description, as a string that stays valid for the perf logger.
 const char * ggml_vk_codegen_name(const ggml_tensor * anchor, const vk_epilogue & ep);
 
+// The node that computes a tensor's data: the tensor itself, or for a view, the node it views.
+const ggml_tensor * ggml_vk_data_source(const ggml_tensor * t);
+
 // Fuses the nodes that follow an anchor into it as a generated epilogue, if possible.
 bool ggml_vk_fuse_epilogue(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph, int node_idx);
 
diff --git src/ggml-vulkan/ggml-vulkan-common.h src/ggml-vulkan/ggml-vulkan-common.h
index 75435427..78475919 100644
--- src/ggml-vulkan/ggml-vulkan-common.h
+++ src/ggml-vulkan/ggml-vulkan-common.h
@@ -214,7 +214,7 @@ void ggml_vk_silu_back(ggml_backend_vk_context * ctx, vk_context& subctx, const
 void ggml_vk_norm(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, ggml_tensor * dst);
 void ggml_vk_group_norm(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, ggml_tensor * dst);
 uint32_t ggml_vk_rms_partials_size(ggml_backend_vk_context * ctx, const ggml_tensor *node);
-void ggml_vk_rms_norm(ggml_backend_vk_context * ctx, vk_context& subctx, const struct ggml_cgraph * cgraph, int node_idx, float * op_params);
+void ggml_vk_rms_norm(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, ggml_tensor * dst);
 void ggml_vk_rms_norm_back(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
 void ggml_vk_l2_norm(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, ggml_tensor * dst);
 void ggml_vk_unary(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, ggml_tensor * dst);
@@ -251,6 +251,13 @@ void ggml_vk_leaky_relu(ggml_backend_vk_context * ctx, vk_context& subctx, const
 vk_pipeline ggml_vk_op_get_pipeline(ggml_backend_vk_context * ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * src2, const ggml_tensor * dst, ggml_op op);
 vk_pipeline ggml_vk_add_rms_pipeline(ggml_backend_vk_context * ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
 
+// internal ops, see ggml_internal_op_id
+bool ggml_vk_internal_op_supported(const vk_device & device, const ggml_tensor * op);
+void ggml_vk_op_internal(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst);
+// bit i is set if the op updates source i in place, not for the rows of ggml_internal_cache_fill
+uint32_t ggml_vk_internal_op_src_write_mask(const ggml_tensor * node);
+bool ggml_vk_internal_op_is_cache_fill(const ggml_tensor * node);
+
 // graph
 void ggml_vk_preallocate_buffers(ggml_backend_vk_context * ctx, vk_context subctx);
 bool ggml_vk_build_graph(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, int node_idx, ggml_tensor *node_begin, int node_idx_begin, bool last_node, bool almost_ready, bool submit);
@@ -259,15 +266,12 @@ void ggml_vk_graph_cleanup(ggml_backend_vk_context * ctx);
 void ggml_vk_cleanup(ggml_backend_vk_context * ctx);
 void ggml_vk_synchronize(ggml_backend_vk_context * ctx);
 bool ggml_vk_is_empty(ggml_tensor * node);
-bool ggml_vk_can_fuse(const ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops);
 bool ggml_vk_can_fuse_ssm_conv(const struct ggml_cgraph * cgraph, int node_idx, int num_extra);
 bool ggml_vk_can_fuse_topk_moe(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx, topk_moe_mode mode);
 bool ggml_vk_can_fuse_topk_qsa(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx);
 bool ggml_vk_can_fuse_rope_set_rows(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx);
-bool ggml_vk_can_fuse_rms_norm_set_rows(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx);
 bool ggml_vk_can_fuse_snake(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx);
 bool ggml_vk_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b, bool elementwise);
-bool ggml_vk_can_fuse_rms_norm_mul_rope(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx);
 uint32_t ggml_vk_fuse_multi_add(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx);
 bool ggml_vk_overlaps_unsynced(const ggml_tensor * node, const std::vector<const ggml_tensor *> & unsynced_nodes);
 bool ggml_vk_add_rms_partials(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph, int node_idx, int n_fused, const vk_epilogue * epilogue, bool & fits);
diff --git src/ggml-vulkan/ggml-vulkan-internal-ops.cpp src/ggml-vulkan/ggml-vulkan-internal-ops.cpp
new file mode 100644
index 00000000..461c8834
--- /dev/null
+++ src/ggml-vulkan/ggml-vulkan-internal-ops.cpp
@@ -0,0 +1,208 @@
+#include "ggml-vulkan-common.h"
+
+#include <algorithm>
+#include <cstring>
+
+// the internal ops, see ggml_internal_op_id
+
+// the MoE expert cache: ggml-cuda/internal-ops.cu describes the three ops and their tensors, tests/test-moe-cache-ops.cpp has a reference
+// the shaders read and write all the tensors through buffer device addresses, the one binding is not used
+
+#define VK_CACHE_MAX_EXPERT 1024 // see cache_assign.comp and cache_lru.glsl
+#define VK_CACHE_MAX_IDS    256
+#define VK_CACHE_MAX_CLASS  32
+#define VK_CACHE_FILL_WG    4
+
+static uint64_t ggml_vk_tensor_bda(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
+    const vk_subbuffer buf = ggml_vk_tensor_subbuffer(ctx, t, true);
+    GGML_ASSERT(buf.buffer->bda_addr != 0);
+    return buf.buffer->bda_addr + buf.offset + get_misalign_bytes(ctx, t);
+}
+
+// op: params layer, n_slots, n_class; map is NULL for book
+static bool ggml_vk_cache_state_supported(
+        const vk_device & device, const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
+        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
+    if (device->pipeline_cache_assign == nullptr) {
+        return false;
+    }
+    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
+        if (t == nullptr || !ggml_is_contiguous(t)) {
+            return false;
+        }
+    }
+    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
+    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
+    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
+
+    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
+        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
+        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
+        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
+        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= VK_CACHE_MAX_CLASS && decay->ne[0] >= n_class &&
+        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
+}
+
+// ids, dst and map are NULL for book
+static vk_op_cache_lru_push_constants ggml_vk_cache_lru_push_constants(
+        const ggml_backend_vk_context * ctx, const ggml_tensor * op, const ggml_tensor * ids, const ggml_tensor * dst, const ggml_tensor * map,
+        const ggml_tensor * lru, const ggml_tensor * crf, const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
+    const auto bda = [&](const ggml_tensor * t) { return t != nullptr ? ggml_vk_tensor_bda(ctx, t) : 0; };
+
+    const int32_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
+
+    return {
+        bda(ids), bda(dst), bda(map), bda(lru), bda(crf), bda(last_use), bda(clock), bda(decay),
+        op->op_params[GGML_INTERNAL_OP_PARAMS + 0], op->op_params[GGML_INTERNAL_OP_PARAMS + 1],
+        (int32_t) crf->ne[0], (int32_t) crf->ne[1], n_class, (int32_t) (decay->ne[0] - n_class),
+        ids != nullptr ? (int32_t) ggml_nelements(ids) : 0, ids != nullptr ? (int32_t) ggml_nrows(ids) : 0,
+    };
+}
+
+static bool ggml_vk_cache_assign_supported(const vk_device & device, const ggml_tensor * op) {
+    const ggml_tensor * ids = op->src[0];
+    // not with a share (the carry), see ggml-cuda/internal-ops.cu: that lookup stays on the host
+    if (op->src[7] != nullptr) {
+        return false;
+    }
+    if (ids == nullptr || op->src[1] == nullptr || !ggml_vk_cache_state_supported(device, op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
+        return false;
+    }
+    const int64_t n_ids    = ggml_nelements(ids);
+    const int64_t n_expert = op->src[3]->ne[0];
+    const int64_t n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
+    const int64_t n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
+    const int64_t n_log    = (ggml_nelements(op->src[2]) - (4*n_slots + 2*n_class + 4))/2;
+
+    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
+        op->ne[0] == n_ids && op->ne[1] == 4 && n_ids > 0 &&
+        std::min(n_ids, n_expert) <= std::min(n_slots, n_log) &&
+        n_expert <= VK_CACHE_MAX_EXPERT && n_ids <= VK_CACHE_MAX_IDS;
+}
+
+static void ggml_vk_cache_assign(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
+    const vk_op_cache_lru_push_constants pc = ggml_vk_cache_lru_push_constants(
+        ctx, dst, dst->src[0], dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);
+
+    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_cache_assign, 1);
+    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_cache_assign, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { 1, 1, 1 });
+}
+
+static bool ggml_vk_cache_book_supported(const vk_device & device, const ggml_tensor * op) {
+    return ggml_vk_cache_state_supported(device, op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
+        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
+        op->src[1] != nullptr && op->src[1]->ne[0] <= VK_CACHE_MAX_IDS;
+}
+
+// in place on lru
+static void ggml_vk_cache_book(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
+    const vk_op_cache_lru_push_constants pc = ggml_vk_cache_lru_push_constants(
+        ctx, dst, nullptr, nullptr, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);
+
+    ggml_pipeline_request_descriptor_sets(ctx, ctx->device->pipeline_cache_book, 1);
+    ggml_vk_dispatch_pipeline(ctx, subctx, ctx->device->pipeline_cache_book, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { 1, 1, 1 });
+}
+
+static const void * ggml_vk_cache_fill_host(const ggml_tensor * op) {
+    int64_t addr;
+    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
+    return (const void *) (intptr_t) addr;
+}
+
+// the buffer device address of host memory of the device, 0 if the device cannot read it
+static uint64_t ggml_vk_cache_fill_host_bda(const vk_device & device, const ggml_tensor * op) {
+    vk_buffer buf    = nullptr;
+    size_t    offset = 0;
+    ggml_vk_host_get(device, ggml_vk_cache_fill_host(op), buf, offset);
+    return buf != nullptr && buf->bda_addr != 0 ? buf->bda_addr + offset : 0;
+}
+
+static bool ggml_vk_cache_fill_supported(const vk_device & device, const ggml_tensor * op) {
+    const ggml_tensor * fills = op->src[0];
+    const ggml_tensor * rows  = op->src[1];
+    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
+
+    if (device->pipeline_cache_fill_u32 == nullptr || fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
+            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
+        return false;
+    }
+    // the copy is in units of 4 bytes
+    if (rows->view_offs % 4 != 0 || rows->nb[dim] % 4 != 0 || rows->nb[dim]/4 > UINT32_MAX) {
+        return false;
+    }
+
+    // the device must be able to read the host memory, a graph that is only measured has none
+    if (ggml_vk_cache_fill_host(op) == nullptr) {
+        return true;
+    }
+    const uint64_t host = ggml_vk_cache_fill_host_bda(device, op);
+    return host != 0 && host % 4 == 0;
+}
+
+// the result is the list, in place: no barrier until a node takes the result, see ggml_vk_build_graph
+static void ggml_vk_cache_fill(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
+    const ggml_tensor * rows = dst->src[1];
+    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
+
+    const uint64_t host      = ggml_vk_cache_fill_host_bda(ctx->device, dst);
+    const uint64_t rows_addr = ggml_vk_tensor_bda(ctx, rows);
+    const uint64_t row_size  = rows->nb[dim];
+    GGML_ASSERT(host != 0);
+
+    const bool    v4       = ((host | rows_addr | row_size) & 15) == 0;
+    vk_pipeline & pipeline = v4 ? ctx->device->pipeline_cache_fill_v4 : ctx->device->pipeline_cache_fill_u32;
+
+    const vk_op_cache_fill_push_constants pc = {
+        ggml_vk_tensor_bda(ctx, dst), host, rows_addr, row_size, (uint32_t) dst->ne[0], (uint32_t) (row_size/(v4 ? 16 : 4)),
+    };
+
+    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
+    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { ggml_vk_tensor_subbuffer(ctx, dst, true) }, pc, { VK_CACHE_FILL_WG, 1, 1 });
+}
+
+struct ggml_vk_internal_op {
+    const char * id;
+    bool (*supported)(const vk_device & device, const ggml_tensor * op);
+    void (*forward)(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst);
+    uint32_t src_write_mask;
+};
+
+static const ggml_vk_internal_op ggml_vk_internal_ops[] = {
+    { "ggml_internal_cache_assign", ggml_vk_cache_assign_supported, ggml_vk_cache_assign, 1u << 1 | 1u << 2 | 1u << 3 | 1u << 4 }, // map, lru, crf, last_use
+    { "ggml_internal_cache_book",   ggml_vk_cache_book_supported,   ggml_vk_cache_book,   1u << 2 | 1u << 3 | 1u << 4           }, // crf, last_use, clock
+    { "ggml_internal_cache_fill",   ggml_vk_cache_fill_supported,   ggml_vk_cache_fill,   0                                     },
+};
+
+static const ggml_vk_internal_op * ggml_vk_internal_op_find(const ggml_tensor * op) {
+    const char * id = ggml_internal_op_id(op);
+    if (id == nullptr) {
+        return nullptr;
+    }
+    for (const ggml_vk_internal_op & iop : ggml_vk_internal_ops) {
+        if (strcmp(iop.id, id) == 0) {
+            return &iop;
+        }
+    }
+    return nullptr;
+}
+
+uint32_t ggml_vk_internal_op_src_write_mask(const ggml_tensor * node) {
+    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(node);
+    return iop != nullptr ? iop->src_write_mask : 0;
+}
+
+bool ggml_vk_internal_op_is_cache_fill(const ggml_tensor * node) {
+    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(node);
+    return iop != nullptr && iop->forward == ggml_vk_cache_fill;
+}
+
+bool ggml_vk_internal_op_supported(const vk_device & device, const ggml_tensor * op) {
+    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(op);
+    return iop != nullptr && iop->supported(device, op);
+}
+
+void ggml_vk_op_internal(ggml_backend_vk_context * ctx, vk_context & subctx, ggml_tensor * dst) {
+    const ggml_vk_internal_op * iop = ggml_vk_internal_op_find(dst);
+    GGML_ASSERT(iop != nullptr);
+    iop->forward(ctx, subctx, dst);
+}
diff --git src/ggml-vulkan/ggml-vulkan-push-constants.h src/ggml-vulkan/ggml-vulkan-push-constants.h
index 404f3c2a..e1ad7868 100644
--- src/ggml-vulkan/ggml-vulkan-push-constants.h
+++ src/ggml-vulkan/ggml-vulkan-push-constants.h
@@ -686,9 +686,12 @@ struct vk_op_rope_push_constants {
 
 static_assert(sizeof(vk_op_rope_push_constants) <= 128, "sizeof(vk_op_rope_push_constants) must be <= 128");
 
-struct vk_op_rms_norm_mul_rope_push_constants {
-    vk_op_binary_push_constants bin;
-    vk_op_rope_push_constants rope;
+struct vk_op_rms_norm_push_constants {
+    uint32_t ne00; uint32_t ne02; uint32_t ne03;
+    uint32_t nb01; uint32_t nb02; uint32_t nb03;
+    uint32_t a_offset; uint32_t d_offset;
+    float eps;
+    uint32_t num_partials;
 };
 
 struct vk_op_soft_max_push_constants {
@@ -1173,6 +1176,15 @@ template <> inline void init_pushconst_tensor_offsets(ggml_backend_vk_context *
     GGML_UNUSED(src3);
 }
 
+template <> inline void init_pushconst_tensor_offsets(ggml_backend_vk_context * ctx, vk_op_rms_norm_push_constants &p, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * src2, const ggml_tensor * src3, ggml_tensor * dst) {
+    p.a_offset = get_misalign_bytes(ctx, src0) / ggml_type_size(src0->type);
+    p.d_offset = get_misalign_bytes(ctx, dst)  / ggml_type_size(dst->type);
+
+    GGML_UNUSED(src1);
+    GGML_UNUSED(src2);
+    GGML_UNUSED(src3);
+}
+
 template <> inline void init_pushconst_tensor_offsets(ggml_backend_vk_context * ctx, vk_op_fwht_push_constants &p, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * src2, const ggml_tensor * src3, ggml_tensor * dst) {
     p.src_offset = get_misalign_bytes(ctx, src0) / ggml_type_size(src0->type);
     p.dst_offset = get_misalign_bytes(ctx, dst)  / ggml_type_size(dst->type);
@@ -1402,19 +1414,31 @@ template <> inline void init_pushconst_tensor_offsets(ggml_backend_vk_context *
     GGML_UNUSED(src3);
 }
 
-static vk_op_binary_push_constants ggml_vk_rms_norm_push_constants(
-        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
-        float eps, uint32_t num_partials) {
-    const uint32_t src0_type_size = ggml_type_size(src0->type);
-    const uint32_t src1_type_size = ggml_type_size(src1->type);
-    const uint32_t dst_type_size = ggml_type_size(dst->type);
-
-    return {
-        (uint32_t)ggml_nelements(src0),
-        (uint32_t)src0->ne[0], (uint32_t)src0->ne[1], (uint32_t)src0->ne[2],(uint32_t)src0->ne[3], (uint32_t)src0->nb[0] / src0_type_size, (uint32_t)src0->nb[1] / src0_type_size, (uint32_t)src0->nb[2] / src0_type_size, (uint32_t)src0->nb[3] / src0_type_size,
-        (uint32_t)src1->ne[0], (uint32_t)src1->ne[1], (uint32_t)src1->ne[2],(uint32_t)src1->ne[3], (uint32_t)src1->nb[0] / src1_type_size, (uint32_t)src1->nb[1] / src1_type_size, (uint32_t)src1->nb[2] / src1_type_size, (uint32_t)src1->nb[3] / src1_type_size,
-        (uint32_t) dst->ne[0], (uint32_t) dst->ne[1], (uint32_t) dst->ne[2],(uint32_t) dst->ne[3], (uint32_t) dst->nb[0] /  dst_type_size, (uint32_t) dst->nb[1] /  dst_type_size, (uint32_t) dst->nb[2] /  dst_type_size, (uint32_t) dst->nb[3] /  dst_type_size,
-        0,
-        eps, 0.0f, (int32_t)num_partials,
-    };
-}
+// see cache_lru.glsl and cache_fill.comp, the addresses are buffer device addresses
+struct vk_op_cache_lru_push_constants {
+    uint64_t ids;
+    uint64_t dst;
+    uint64_t map;
+    uint64_t lru;
+    uint64_t crf;
+    uint64_t last_use;
+    uint64_t clock;
+    uint64_t decay;
+    int32_t  layer;
+    int32_t  n_slots;
+    int32_t  n_expert;
+    int32_t  n_layer;
+    int32_t  n_class;
+    int32_t  n_decay;
+    int32_t  n_ids;
+    int32_t  n_tokens;
+};
+
+struct vk_op_cache_fill_push_constants {
+    uint64_t fills;
+    uint64_t host;
+    uint64_t rows;
+    uint64_t row_size;
+    uint32_t n;
+    uint32_t n_unit;
+};
diff --git src/ggml-vulkan/ggml-vulkan-types.h src/ggml-vulkan/ggml-vulkan-types.h
index 590d66a7..6c7c02ea 100644
--- src/ggml-vulkan/ggml-vulkan-types.h
+++ src/ggml-vulkan/ggml-vulkan-types.h
@@ -365,6 +365,7 @@ struct vk_matmul_pipeline_pair {
     vk_pipeline aligned_k_tail;
     uint32_t align;
     uint32_t narrow_n_max = 0;
+    uint32_t subgroup_count = 0;
 };
 
 struct vk_tile_config {
@@ -485,6 +486,8 @@ enum vk_device_architecture {
     QUALCOMM_ADRENO,
 };
 
+static_assert(AMD_RDNA4 == 5 && INTEL_XE2 == 10, "update VK_ARCH_* in mul_mmq_cm1.comp");
+
 enum vk_conv_shapes {
     CONV_SHAPE_128x128,
     CONV_SHAPE_64x32,
@@ -685,14 +688,6 @@ static constexpr std::initializer_list<std::array<int, 3>> topk_qsa_edges {
     { 6, 0, 5 }, // top_k->src[0]   == add
 };
 
-static constexpr std::initializer_list<ggml_op> rms_norm_mul_add_mul_pattern { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL };
-
-static constexpr std::initializer_list<ggml_op> rms_norm_mul_add_pattern     { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
-
-static constexpr std::initializer_list<ggml_op> rms_norm_mul_rope_view_set_rows_pattern { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
-
-static constexpr std::initializer_list<ggml_op> rms_norm_view_set_rows_pattern { GGML_OP_RMS_NORM, GGML_OP_VIEW, GGML_OP_SET_ROWS };
-
 static constexpr std::initializer_list<ggml_op> rope_view_set_rows_pattern { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
 
 // scale_out*sigmoid(scale_in*x) as the hc_post weights (qwen4exp hc_combine)
@@ -782,33 +777,11 @@ enum topk_moe_mode {
     TOPK_MOE_COUNT,
 };
 
-enum rms_norm_mode {
-    RMS_NORM_MUL,
-    RMS_NORM_MUL_ADD,
-    RMS_NORM_MUL_ADD_MUL,
-    RMS_NORM_MUL_ROPE,
-    RMS_NORM_MUL_ROPE_VIEW_SET_ROWS,
-    RMS_NORM_VIEW_SET_ROWS,
-    RMS_NORM_COUNT,
-};
-
 static constexpr std::initializer_list<std::array<int, 3>> rope_view_set_rows_edges {
     { 1, 0, 0 }, // view->src[0]     == rope
     { 2, 0, 1 }, // set_rows->src[0] == view
 };
 
-static constexpr std::initializer_list<std::array<int, 3>> rms_norm_mul_rope_view_set_rows_edges {
-    { 1, 0, 0 }, // mul->src[0]      == rms
-    { 2, 0, 1 }, // rope->src[0]     == mul
-    { 3, 0, 2 }, // view->src[0]     == rope
-    { 4, 0, 3 }, // set_rows->src[0] == view
-};
-
-static constexpr std::initializer_list<std::array<int, 3>> rms_norm_view_set_rows_edges {
-    { 1, 0, 0 }, // view->src[0]     == rms_norm
-    { 2, 0, 1 }, // set_rows->src[0] == view
-};
-
 static constexpr std::array<ggml_type, 10> lightning_indexer_k_types = {
     GGML_TYPE_F32,
     GGML_TYPE_F16,
@@ -1072,20 +1045,9 @@ struct vk_device_struct {
     vk_pipeline pipeline_set_rows_i64[3][GGML_TYPE_COUNT];
     vk_pipeline pipeline_norm_f32;
     vk_pipeline pipeline_group_norm_f32;
-    // [src/dst 0=fp32,1=bf16][mul]
-    std::array<vk_pipeline, 3> pipeline_rms_norm[2][2];
-    // [src/dst 0=fp32,1=bf16][residual 0=fp32,1=bf16][post mul]
-    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_add[2][2][2];
-    vk_pipeline pipeline_rms_norm_mul_add_partials_f32;
-    vk_pipeline pipeline_rms_norm_mul_add_mul_partials_f32;
-    vk_pipeline pipeline_rms_norm_set_rows_f32_f32;
-    vk_pipeline pipeline_rms_norm_set_rows_f32_f16;
+    // [src/dst 0=fp32,1=bf16]
+    std::array<vk_pipeline, 3> pipeline_rms_norm[2];
     vk_pipeline pipeline_rms_norm_partials_f32;
-    vk_pipeline pipeline_rms_norm_mul_partials_f32;
-    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_rope_f32_f32;
-    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_rope_f32_f16;
-    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_rope_bf16_bf16;
-    std::array<vk_pipeline, 3> pipeline_rms_norm_mul_rope_bf16_f16;
     vk_pipeline pipeline_rms_norm_back_f32;
     vk_pipeline pipeline_l2_norm_f32;
 
@@ -1219,6 +1181,12 @@ struct vk_device_struct {
     vk_pipeline pipeline_count_experts;
     vk_pipeline pipeline_count_experts_bf16;
 
+    // the internal ops of the MoE expert cache
+    vk_pipeline pipeline_cache_assign;
+    vk_pipeline pipeline_cache_book;
+    vk_pipeline pipeline_cache_fill_v4;
+    vk_pipeline pipeline_cache_fill_u32;
+
     // [2] is for whether to take n_experts from spec constant (0) or push constant (1)
     vk_pipeline pipeline_topk_moe[num_topk_moe_pipelines][2];
 
@@ -1582,6 +1550,8 @@ struct ggml_backend_vk_context {
     std::vector<const ggml_tensor *> unsynced_nodes_read;
     // The unsynced_nodes_written from expensive dispatches, which generated epilogues avoid reading.
     std::vector<const ggml_tensor *> unsynced_nodes_written_expensive;
+    // the copies of ggml_internal_cache_fill since the last sync: a node that takes the result of one of them follows it
+    std::vector<const ggml_tensor *> unsynced_cache_fills;
     // Track which prealloc buffers have pending reads that need to be synchronized.
     // These are checked before writing to the buffer (and call ggml_vk_sync_buffers if set),
     // and set to true after the buffer contents are consumed.
@@ -1633,7 +1603,6 @@ struct ggml_backend_vk_context {
     // QSA indexer gather+add+top_k fused into one radix-select
     bool fused_topk_qsa {};
     bool fused_hc_post_gate {};
-    rms_norm_mode fused_rms_norm_mode {RMS_NORM_COUNT};
     vk_moe_fusion fused_moe {VK_MOE_NONE};
 
     // for GGML_VK_PERF_LOGGER
diff --git src/ggml-vulkan/ggml-vulkan.cpp src/ggml-vulkan/ggml-vulkan.cpp
index b43982b5..f7e4de61 100644
--- src/ggml-vulkan/ggml-vulkan.cpp
+++ src/ggml-vulkan/ggml-vulkan.cpp
@@ -3205,6 +3205,9 @@ void ggml_vk_load_shaders(vk_device& device, vk_pipeline requested) {
                     vk_matmul_pipeline_pair pair{};
                     pair.align = tc.align;
                     pair.narrow_n_max = tc.narrow_n_max;
+                    if (tc.warptile.size() > WARP_SIZE_IDX) {
+                        pair.subgroup_count = tc.warptile[0] / tc.warptile[WARP_SIZE_IDX];
+                    }
                     if (!key.stream_k) {
                         pair.unaligned = std::make_shared<vk_pipeline_struct>();
                     }
@@ -4656,7 +4659,6 @@ void ggml_vk_load_shaders(vk_device& device, vk_pipeline requested) {
     ggml_vk_create_pipeline(device, device->pipeline_group_norm_f32, "group_norm_f32", group_norm_f32_len, group_norm_f32_data, "main", 2, sizeof(vk_op_push_constants), {1, 1, 1}, {}, 1);
 
     const bool rms_subgroups = (device->vendor_id == VK_VENDOR_ID_INTEL || device->vendor_id == VK_VENDOR_ID_NVIDIA || device->vendor_id == VK_VENDOR_ID_AMD) && device->subgroup_arithmetic && device->subgroup_require_full_support;
-    const uint32_t rms_set_rows_block_size = 128;
     // the unrolled fixed-count loop variants miscompile on Qualcomm's driver
     const uint32_t rms_unroll = device->driver_id != vk::DriverId::eQualcommProprietary;
 #define RMS_SHADER(name) (rms_subgroups ? name##_subgroup_len : name##_len), (rms_subgroups ? name##_subgroup_data : name##_data)
@@ -4664,34 +4666,10 @@ void ggml_vk_load_shaders(vk_device& device, vk_pipeline requested) {
     for (uint32_t i = 0; i < 3; ++i) {
         const uint32_t block_size = 128u << i;
         const std::string suffix = "_" + std::to_string(block_size);
-        ggml_vk_create_pipeline2(device, device->pipeline_rms_norm[0][0][i], "rms_norm_f32" + suffix, RMS_SHADER(rms_norm_f32), "main", 4, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 0, 0, block_size, rms_unroll}, 1, true, rms_subgroups);
-        ggml_vk_create_pipeline2(device, device->pipeline_rms_norm[0][1][i], "rms_norm_mul_f32" + suffix, RMS_SHADER(rms_norm_f32), "main", 4, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 1, 0, block_size, rms_unroll}, 1, true, rms_subgroups);
-        ggml_vk_create_pipeline2(device, device->pipeline_rms_norm[1][0][i], "rms_norm_bf16" + suffix, RMS_SHADER(rms_norm_bf16), "main", 4, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 0, 0, block_size, rms_unroll}, 1, true, rms_subgroups);
-        ggml_vk_create_pipeline2(device, device->pipeline_rms_norm[1][1][i], "rms_norm_mul_bf16" + suffix, RMS_SHADER(rms_norm_bf16), "main", 4, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 1, 0, block_size, rms_unroll}, 1, true, rms_subgroups);
-        for (uint32_t pm : {0, 1}) {
-            const std::string name = pm ? "rms_norm_mul_add_mul" : "rms_norm_mul_add";
-            ggml_vk_create_pipeline2(device, device->pipeline_rms_norm_mul_add[0][0][pm][i], name + "_f32" + suffix, RMS_SHADER(rms_norm_mul_add_f32), "main", 5, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 1, pm, block_size, rms_unroll}, 1, true, rms_subgroups);
-            ggml_vk_create_pipeline2(device, device->pipeline_rms_norm_mul_add[1][0][pm][i], name + "_bf16_f32" + suffix, RMS_SHADER(rms_norm_mul_add_bf16_f32), "main", 5, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 1, pm, block_size, rms_unroll}, 1, true, rms_subgroups);
-            ggml_vk_create_pipeline2(device, device->pipeline_rms_norm_mul_add[1][1][pm][i], name + "_bf16_bf16" + suffix, RMS_SHADER(rms_norm_mul_add_bf16_bf16), "main", 5, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 1, pm, block_size, rms_unroll}, 1, true, rms_subgroups);
-        }
-    }
-    ggml_vk_create_pipeline(device, device->pipeline_rms_norm_mul_add_partials_f32, "rms_norm_mul_add_partials_f32", rms_norm_mul_add_partials_f32_len, rms_norm_mul_add_partials_f32_data, "main", 6, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 1, 0}, 1, true);
-    ggml_vk_create_pipeline(device, device->pipeline_rms_norm_mul_add_mul_partials_f32, "rms_norm_mul_add_mul_partials_f32", rms_norm_mul_add_partials_f32_len, rms_norm_mul_add_partials_f32_data, "main", 6, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 1, 1}, 1, true);
-    ggml_vk_create_pipeline(device, device->pipeline_rms_norm_set_rows_f32_f32, "rms_norm_set_rows_f32_f32", RMS_SHADER(rms_norm_set_rows_f32_f32), "main", 4, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 0, 0, rms_set_rows_block_size, rms_unroll}, 1, true, rms_subgroups);
-    ggml_vk_create_pipeline(device, device->pipeline_rms_norm_set_rows_f32_f16, "rms_norm_set_rows_f32_f16", RMS_SHADER(rms_norm_set_rows_f32_f16), "main", 4, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 0, 0, rms_set_rows_block_size, rms_unroll}, 1, true, rms_subgroups);
-    ggml_vk_create_pipeline(device, device->pipeline_rms_norm_partials_f32, "rms_norm_partials_f32", rms_norm_partials_f32_len, rms_norm_partials_f32_data, "main", 4, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 0}, 1, true);
-    ggml_vk_create_pipeline(device, device->pipeline_rms_norm_mul_partials_f32, "rms_norm_mul_partials_f32", rms_norm_partials_f32_len, rms_norm_partials_f32_data, "main", 4, sizeof(vk_op_binary_push_constants), {1, 1, 1}, {0, 1}, 1, true);
-
-    if (sizeof(vk_op_rms_norm_mul_rope_push_constants) <= device->properties.limits.maxPushConstantsSize) {
-        for (uint32_t i = 0; i < 3; ++i) {
-            const uint32_t block_size = 128u << i;
-            const std::string suffix = "_" + std::to_string(block_size);
-            ggml_vk_create_pipeline2(device, device->pipeline_rms_norm_mul_rope_f32_f32[i], "rms_norm_mul_rope_f32_f32" + suffix, RMS_SHADER(rms_norm_mul_rope_f32_f32), "main", 7, sizeof(vk_op_rms_norm_mul_rope_push_constants), {1, 1, 1}, {0, 1, 0, block_size, rms_unroll}, 1, true, rms_subgroups);
-            ggml_vk_create_pipeline2(device, device->pipeline_rms_norm_mul_rope_f32_f16[i], "rms_norm_mul_rope_f32_f16" + suffix, RMS_SHADER(rms_norm_mul_rope_f32_f16), "main", 7, sizeof(vk_op_rms_norm_mul_rope_push_constants), {1, 1, 1}, {0, 1, 0, block_size, rms_unroll}, 1, true, rms_subgroups);
-            ggml_vk_create_pipeline2(device, device->pipeline_rms_norm_mul_rope_bf16_bf16[i], "rms_norm_mul_rope_bf16_bf16" + suffix, RMS_SHADER(rms_norm_mul_rope_bf16_bf16), "main", 7, sizeof(vk_op_rms_norm_mul_rope_push_constants), {1, 1, 1}, {0, 1, 0, block_size, rms_unroll}, 1, true, rms_subgroups);
-            ggml_vk_create_pipeline2(device, device->pipeline_rms_norm_mul_rope_bf16_f16[i], "rms_norm_mul_rope_bf16_f16" + suffix, RMS_SHADER(rms_norm_mul_rope_bf16_f16), "main", 7, sizeof(vk_op_rms_norm_mul_rope_push_constants), {1, 1, 1}, {0, 1, 0, block_size, rms_unroll}, 1, true, rms_subgroups);
-        }
+        ggml_vk_create_pipeline2(device, device->pipeline_rms_norm[0][i], "rms_norm_f32" + suffix, RMS_SHADER(rms_norm_f32), "main", 2, sizeof(vk_op_rms_norm_push_constants), {1, 1, 1}, {block_size, rms_unroll}, 1, true, rms_subgroups);
+        ggml_vk_create_pipeline2(device, device->pipeline_rms_norm[1][i], "rms_norm_bf16" + suffix, RMS_SHADER(rms_norm_bf16), "main", 2, sizeof(vk_op_rms_norm_push_constants), {1, 1, 1}, {block_size, rms_unroll}, 1, true, rms_subgroups);
     }
+    ggml_vk_create_pipeline(device, device->pipeline_rms_norm_partials_f32, "rms_norm_partials_f32", rms_norm_partials_f32_len, rms_norm_partials_f32_data, "main", 3, sizeof(vk_op_rms_norm_push_constants), {1, 1, 1}, {}, 1, true);
 #undef RMS_SHADER
 
     ggml_vk_create_pipeline(device, device->pipeline_rms_norm_back_f32, "rms_norm_back_f32", rms_norm_back_f32_len, rms_norm_back_f32_data, "main", 3, sizeof(vk_op_push_constants), {1, 1, 1}, {}, 1);
@@ -5122,6 +5100,16 @@ void ggml_vk_load_shaders(vk_device& device, vk_pipeline requested) {
         ggml_vk_create_pipeline(device, device->pipeline_count_experts_bf16, "count_experts_bf16", count_experts_bf16_len, count_experts_bf16_data, "main", 3, sizeof(vk_op_count_experts_push_constants), {1, 1, 1}, {}, 1, true);
     }
 
+    // the internal ops of the MoE expert cache read their tensors through buffer device addresses
+    // not with llvmpipe: it reads through an address that all the invocations share also where none of them is active,
+    // as in the pass after the last one of a loop, and the address is then not a valid one
+    if (device->shader_int64 && device->buffer_device_address && device->driver_id != vk::DriverId::eMesaLlvmpipe) {
+        ggml_vk_create_pipeline(device, device->pipeline_cache_assign,   "cache_assign",   cache_assign_len,   cache_assign_data,   "main", 1, sizeof(vk_op_cache_lru_push_constants),  {1, 1, 1}, {}, 1);
+        ggml_vk_create_pipeline(device, device->pipeline_cache_book,     "cache_book",     cache_book_len,     cache_book_data,     "main", 1, sizeof(vk_op_cache_lru_push_constants),  {1, 1, 1}, {}, 1);
+        ggml_vk_create_pipeline(device, device->pipeline_cache_fill_v4,  "cache_fill_v4",  cache_fill_v4_len,  cache_fill_v4_data,  "main", 1, sizeof(vk_op_cache_fill_push_constants), {1, 1, 1}, {}, 1);
+        ggml_vk_create_pipeline(device, device->pipeline_cache_fill_u32, "cache_fill_u32", cache_fill_u32_len, cache_fill_u32_data, "main", 1, sizeof(vk_op_cache_fill_push_constants), {1, 1, 1}, {}, 1);
+    }
+
     // comb holds a token's 4x4 matrix in one 16-lane slice of a subgroup, so it
     // needs at least 16 lanes, pinned to a known size.
     if (device->subgroup_basic && device->subgroup_shuffle && device->subgroup_require_full_support && device->subgroup_size >= 16) {
@@ -7907,8 +7895,16 @@ void deferred_memset(void * dst, uint32_t val, size_t size, std::vector<vk_stagi
     }
 }
 
+// Intel prefers more workgroups in flight
+static uint32_t ggml_vk_core_count_multiplier(const vk_device& device) {
+    if (device->vendor_id != VK_VENDOR_ID_INTEL) {
+        return 1;
+    }
+    return device->architecture == INTEL_XE2 ? 4 : 2;
+}
+
 static uint32_t ggml_vk_guess_split_k(ggml_backend_vk_context * ctx, uint32_t m, uint32_t n, uint32_t k, bool disable_split_k,
-                                     const vk_pipeline & pipeline, bool narrow_n, uint32_t narrow_max_split_k) {
+                                     const vk_pipeline & pipeline, uint32_t subgroup_count, bool narrow_n, uint32_t narrow_max_split_k) {
     VK_LOG_DEBUG("ggml_vk_guess_split_k(" << m << ", " << n << ", " << k << ", " << disable_split_k << ")");
 
     if (disable_split_k) {
@@ -7931,10 +7927,16 @@ static uint32_t ggml_vk_guess_split_k(ggml_backend_vk_context * ctx, uint32_t m,
         uint32_t m_tiles = CEIL_DIV(m, pipeline->wg_denoms[0]);
         uint32_t n_tiles = CEIL_DIV(n, pipeline->wg_denoms[1]);
 
+        uint32_t core_count = ctx->device->shader_core_count;
+        if (ctx->device->vendor_id == VK_VENDOR_ID_INTEL && ctx->device->coopmat_support && subgroup_count != 0) {
+            // The multiplier is for workgroups with 16 subgroups
+            core_count *= std::max(1u, ggml_vk_core_count_multiplier(ctx->device) * 16 / subgroup_count);
+        }
+
         if (k >= 2048) {
-            if (m_tiles * n_tiles <= ctx->device->shader_core_count / 2) {
-                split_k = ctx->device->shader_core_count / (m_tiles * n_tiles);
-            } else if (m_tiles * n_tiles <= ctx->device->shader_core_count * 2 / 3) {
+            if (m_tiles * n_tiles <= core_count / 2) {
+                split_k = core_count / (m_tiles * n_tiles);
+            } else if (m_tiles * n_tiles <= core_count * 2 / 3) {
                 split_k = 3;
             } else if ((ctx->device->architecture == AMD_RDNA3 || ctx->device->architecture == AMD_RDNA4) &&
                        m_tiles * n_tiles > ctx->device->shader_core_count &&
@@ -8260,13 +8262,13 @@ static vk_pipeline ggml_vk_guess_matmul_pipeline_map(ggml_backend_vk_context * c
     return aligned_k_tail && configs[idx].aligned_k_tail ? configs[idx].aligned_k_tail : configs[idx].unaligned;
 }
 
-static uint32_t ggml_vk_guess_matmul_pipeline_align_map(ggml_backend_vk_context * ctx,
+static const vk_matmul_pipeline_pair & ggml_vk_guess_matmul_pipeline_pair(ggml_backend_vk_context * ctx,
         const std::vector<vk_matmul_pipeline_pair>& configs,
         ggml_type type_b, uint32_t m, uint32_t n, bool mul_mat_id) {
     auto& selector = mul_mat_id ? ctx->device->matmul_id_tile_selector : ctx->device->matmul_tile_selector;
     uint32_t idx = selector(type_b, m, n, 0, ctx->device->shader_core_count, configs);
     if (idx >= configs.size()) idx = (uint32_t)configs.size() - 1;
-    return configs[idx].align;
+    return configs[idx];
 }
 
 static uint64_t ggml_vk_mul_mat_id_max_tiles(uint64_t n_experts, uint64_t n_rows, uint32_t bn) {
@@ -8827,7 +8829,8 @@ static bool ggml_vk_mul_mat_q_f16(ggml_backend_vk_context * ctx, vk_context& sub
     const bool batch_aligned = ggml_vk_matmul_batch_aligned(ctx->device, mmp_type_a, mmp_type_b,
                                                             ne02*ne03, stride_batch_x, ne12*ne13, stride_batch_y);
     const bool can_align = !quantize_y && ne01 > 8 && ne11 > 8 && batch_aligned;
-    const uint32_t kpad = quantize_y ? 0 : ggml_vk_align_size(ne10, ggml_vk_guess_matmul_pipeline_align_map(ctx, *mmp_map, mmp_type_b, ne01, ne11, false));
+    const vk_matmul_pipeline_pair & mmp_pair = ggml_vk_guess_matmul_pipeline_pair(ctx, *mmp_map, mmp_type_b, ne01, ne11, false);
+    const uint32_t kpad = quantize_y ? 0 : ggml_vk_align_size(ne10, mmp_pair.align);
     const bool aligned = quantize_y_fp8 ? ggml_vk_fp8_a_aligned(ctx->device, src0, fp8_a_index_size) : can_align && ne10 == kpad;
     const bool aligned_k_tail = can_align && !ctx->device->coopmat2 && ctx->device->coopmat_support &&
                                 mmp_type_a == GGML_TYPE_F16 && ne10 % matmul_fp16_vector_width == 0;
@@ -8860,7 +8863,7 @@ static bool ggml_vk_mul_mat_q_f16(ggml_backend_vk_context * ctx, vk_context& sub
             narrow_max_split_k = tiles_m <= sm_count ? 4 : std::min<int64_t>(4, 2 * tile_n / ne11);
         }
     }
-    uint32_t split_k = ggml_vk_guess_split_k(ctx, ne01, ne11, ne10, disable_split_k, pipeline, narrow_n, narrow_max_split_k);
+    uint32_t split_k = ggml_vk_guess_split_k(ctx, ne01, ne11, ne10, disable_split_k, pipeline, mmp_pair.subgroup_count, narrow_n, narrow_max_split_k);
     if (quantize_y_fp8 && (split_k * ggml_nelements(dst) * sizeof(float) > limits.maxStorageBufferRange ||
         split_k * CEIL_DIV(ne01, pipeline->wg_denoms[0]) > limits.maxComputeWorkGroupCount[0] ||
         CEIL_DIV(ne11, pipeline->wg_denoms[1]) > limits.maxComputeWorkGroupCount[1] ||
@@ -10359,7 +10362,7 @@ static bool ggml_vk_mul_mat_id_q_f16(ggml_backend_vk_context * ctx, vk_context&
 
     const bool batch_aligned = ggml_vk_matmul_batch_aligned(ctx->device, qx_needs_dequant ? f16_type : src0->type, y_kernel_type,
                                                             ne02, stride_batch_x, ne12, stride_batch_y);
-    const uint32_t kpad = quantize_y ? 0 : ggml_vk_align_size(ne10, ggml_vk_guess_matmul_pipeline_align_map(ctx, *mmp_map, y_kernel_type, ne01, nei1, true));
+    const uint32_t kpad = quantize_y ? 0 : ggml_vk_align_size(ne10, ggml_vk_guess_matmul_pipeline_pair(ctx, *mmp_map, y_kernel_type, ne01, nei1, true).align);
     const bool aligned = quantize_y_fp8 ? ggml_vk_fp8_a_aligned(ctx->device, src0, fp8_a_index_size) :
                                         !quantize_y && ne10 == kpad && ne01 > 8 && nei1 > 8 && batch_aligned;
 
@@ -11836,12 +11839,8 @@ void ggml_vk_flash_attn(ggml_backend_vk_context * ctx, vk_context& subctx, const
                             (int64_t)KV >= std::max<int64_t>(4096, min_ratio * (int64_t)n_kv_max) &&
                             (gqa_ratio > 1 || (tuning_params.path == FA_SCALAR && N == 1));
 
-    // Intel prefers more workgroups in flight
-    const uint32_t intel_core_multiplier = ctx->device->architecture == INTEL_XE2 ? 4 : 2;
-    const uint32_t shader_core_count_multiplier = ctx->device->vendor_id == VK_VENDOR_ID_INTEL ? intel_core_multiplier : 1;
-
     // Use a placeholder core count if one isn't available. split_k is a big help for perf.
-    const uint32_t shader_core_count = ctx->device->shader_core_count ? ctx->device->shader_core_count * shader_core_count_multiplier : 16;
+    const uint32_t shader_core_count = ctx->device->shader_core_count ? ctx->device->shader_core_count * ggml_vk_core_count_multiplier(ctx->device) : 16;
 
     // Fold several query tokens into one GQA row tile, so each K/V block is loaded once per gqa_tok tokens
     uint32_t gqa_tok = 1;
@@ -13096,12 +13095,12 @@ vk_pipeline ggml_vk_op_get_pipeline(ggml_backend_vk_context * ctx, const ggml_te
     case GGML_OP_RMS_NORM:
         if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
             if (ctx->do_add_rms_partials) {
-                return ctx->fused_rms_norm_mode == RMS_NORM_MUL ? ctx->device->pipeline_rms_norm_mul_partials_f32 : ctx->device->pipeline_rms_norm_partials_f32;
+                return ctx->device->pipeline_rms_norm_partials_f32;
             }
-            return ggml_vk_rms_norm_pipeline(ctx->device->pipeline_rms_norm[0][ctx->fused_rms_norm_mode == RMS_NORM_MUL], src0->ne[0]);
+            return ggml_vk_rms_norm_pipeline(ctx->device->pipeline_rms_norm[0], src0->ne[0]);
         }
         if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ctx->do_add_rms_partials) {
-            return ggml_vk_rms_norm_pipeline(ctx->device->pipeline_rms_norm[1][ctx->fused_rms_norm_mode == RMS_NORM_MUL], src0->ne[0]);
+            return ggml_vk_rms_norm_pipeline(ctx->device->pipeline_rms_norm[1], src0->ne[0]);
         }
         return nullptr;
     case GGML_OP_RMS_NORM_BACK:
@@ -14079,7 +14078,10 @@ static void ggml_vk_op_f32(ggml_backend_vk_context * ctx, vk_context& subctx, co
         }
     }
 
-    if (op == GGML_OP_ADD || op == GGML_OP_RMS_NORM) {
+    if (op == GGML_OP_RMS_NORM && ctx->do_add_rms_partials) {
+        vk_subbuffer partials_buf = ggml_vk_subbuffer(ctx, ctx->prealloc_add_rms_partials, ctx->prealloc_size_add_rms_partials_offset);
+        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, { src0_buf, dst_buf, partials_buf }, pc, elements);
+    } else if (op == GGML_OP_ADD) {
         vk_subbuffer a_buf = src0_buf;
         if (ctx->do_add_rms_partials) {
             a_buf = ggml_vk_subbuffer(ctx, ctx->prealloc_add_rms_partials, ctx->prealloc_size_add_rms_partials_offset);
@@ -15259,7 +15261,17 @@ static vk_op_rope_push_constants ggml_vk_make_rope_constants(const ggml_tensor *
     return rope;
 }
 
-static void ggml_vk_rms_norm_finish(ggml_backend_vk_context * ctx, const ggml_tensor * src0) {
+void ggml_vk_rms_norm(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, ggml_tensor * dst) {
+    const uint32_t src0_type_size = ggml_type_size(src0->type);
+    const uint32_t num_partials = ctx->do_add_rms_partials ? ggml_vk_rms_num_partials(ctx, dst) : 0;
+
+    ggml_vk_op_f32<vk_op_rms_norm_push_constants>(ctx, subctx, src0, nullptr, nullptr, nullptr, dst, GGML_OP_RMS_NORM, {
+        (uint32_t)src0->ne[0], (uint32_t)src0->ne[2], (uint32_t)src0->ne[3],
+        (uint32_t)src0->nb[1] / src0_type_size, (uint32_t)src0->nb[2] / src0_type_size, (uint32_t)src0->nb[3] / src0_type_size,
+        0, 0, // tensor offsets filled in by init_pushconst_tensor_offsets
+        ggml_get_op_params_f32(dst, 0), num_partials,
+    });
+
     if (ctx->do_add_rms_partials_offset_calculation) {
         ctx->prealloc_size_add_rms_partials_offset += ggml_vk_rms_partials_size(ctx, src0);
         ctx->do_add_rms_partials = false;
@@ -15267,202 +15279,6 @@ static void ggml_vk_rms_norm_finish(ggml_backend_vk_context * ctx, const ggml_te
     }
 }
 
-void ggml_vk_rms_norm(ggml_backend_vk_context * ctx, vk_context& subctx, const struct ggml_cgraph * cgraph, int node_idx, float * op_params) {
-    ggml_tensor * rms = cgraph->nodes[node_idx];
-    const ggml_tensor * src0 = rms->src[0];
-
-    if (ctx->fused_rms_norm_mode == RMS_NORM_VIEW_SET_ROWS) {
-        GGML_ASSERT(ctx->num_additional_fused_ops == 2);
-        ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];
-        const ggml_tensor * indices = set_rows->src[1];
-        vk_op_binary_push_constants pc = ggml_vk_rms_norm_push_constants(src0, src0, set_rows, op_params[0], 0);
-        init_pushconst_tensor_offsets(ctx, pc, src0, src0, nullptr, nullptr, set_rows);
-
-        vk_pipeline pipeline = set_rows->type == GGML_TYPE_F16 ?
-            ctx->device->pipeline_rms_norm_set_rows_f32_f16 : ctx->device->pipeline_rms_norm_set_rows_f32_f32;
-        ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
-        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
-            {
-                ggml_vk_tensor_subbuffer(ctx, src0, true),
-                ggml_vk_tensor_subbuffer(ctx, src0, true),
-                ggml_vk_tensor_subbuffer(ctx, set_rows, true),
-                ggml_vk_tensor_subbuffer(ctx, indices),
-            }, pc, {
-                (uint32_t)src0->ne[1],
-                std::min((uint32_t)src0->ne[2], ctx->device->properties.limits.maxComputeWorkGroupCount[1]),
-                std::min((uint32_t)src0->ne[3], ctx->device->properties.limits.maxComputeWorkGroupCount[2]),
-            });
-        ggml_vk_rms_norm_finish(ctx, src0);
-        return;
-    }
-
-    if (ctx->fused_rms_norm_mode == RMS_NORM_MUL_ADD || ctx->fused_rms_norm_mode == RMS_NORM_MUL_ADD_MUL) {
-        ggml_tensor * mul = cgraph->nodes[node_idx + 1];
-        ggml_tensor * add = cgraph->nodes[node_idx + 2];
-        const ggml_tensor * weight = mul->src[0] == rms ? mul->src[1] : mul->src[0];
-        const ggml_tensor * residual = add->src[0] == mul ? add->src[1] : add->src[0];
-        const bool do_post_multiply = ctx->fused_rms_norm_mode == RMS_NORM_MUL_ADD_MUL;
-        GGML_ASSERT(ctx->num_additional_fused_ops == (do_post_multiply ? 3 : 2));
-        ggml_tensor * dst = do_post_multiply ? cgraph->nodes[node_idx + 3] : add;
-        const ggml_tensor * post_scale = do_post_multiply ?
-            (dst->src[0] == add ? dst->src[1] : dst->src[0]) : src0;
-
-        const uint32_t num_partials = ctx->do_add_rms_partials ? ggml_vk_rms_num_partials(ctx, dst) : 0;
-        vk_op_binary_push_constants pc = ggml_vk_rms_norm_push_constants(src0, weight, dst, op_params[0], num_partials);
-        init_pushconst_tensor_offsets(ctx, pc, src0, weight, residual, post_scale, dst);
-
-        vk_pipeline pipeline;
-        if (ctx->do_add_rms_partials) {
-            GGML_ASSERT(src0->type == GGML_TYPE_F32);
-            pipeline = do_post_multiply ?
-                ctx->device->pipeline_rms_norm_mul_add_mul_partials_f32 : ctx->device->pipeline_rms_norm_mul_add_partials_f32;
-        } else {
-            const bool src0_bf16 = src0->type == GGML_TYPE_BF16;
-            const bool residual_bf16 = residual->type == GGML_TYPE_BF16;
-            pipeline = ggml_vk_rms_norm_pipeline(ctx->device->pipeline_rms_norm_mul_add[src0_bf16][residual_bf16][do_post_multiply], src0->ne[0]);
-        }
-        ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
-        if (ctx->do_add_rms_partials) {
-            ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
-                {
-                    ggml_vk_tensor_subbuffer(ctx, src0, true),
-                    ggml_vk_tensor_subbuffer(ctx, weight, true),
-                    ggml_vk_tensor_subbuffer(ctx, dst, true),
-                    ggml_vk_subbuffer(ctx, ctx->prealloc_add_rms_partials, ctx->prealloc_size_add_rms_partials_offset),
-                    ggml_vk_tensor_subbuffer(ctx, residual),
-                    ggml_vk_tensor_subbuffer(ctx, post_scale),
-                }, pc, { (uint32_t)CEIL_DIV(src0->ne[0], 128), 1, 1 });
-        } else {
-            ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
-                {
-                    ggml_vk_tensor_subbuffer(ctx, src0, true),
-                    ggml_vk_tensor_subbuffer(ctx, weight, true),
-                    ggml_vk_tensor_subbuffer(ctx, dst, true),
-                    ggml_vk_tensor_subbuffer(ctx, residual),
-                    ggml_vk_tensor_subbuffer(ctx, post_scale),
-                }, pc, {
-                    (uint32_t)src0->ne[1],
-                    std::min((uint32_t)src0->ne[2], ctx->device->properties.limits.maxComputeWorkGroupCount[1]),
-                    std::min((uint32_t)src0->ne[3], ctx->device->properties.limits.maxComputeWorkGroupCount[2]),
-                });
-        }
-        ggml_vk_rms_norm_finish(ctx, src0);
-        return;
-    }
-
-    ggml_tensor * dst;
-    const ggml_tensor * src1;
-
-    if (ctx->fused_rms_norm_mode != RMS_NORM_COUNT) {
-        ggml_tensor * mul = cgraph->nodes[node_idx + 1];
-        dst = mul;
-        src1 = mul->src[0] == rms ? mul->src[1] : mul->src[0];
-    } else {
-        dst = rms;
-        src1 = src0;
-    }
-
-    const uint32_t num_partials = ctx->do_add_rms_partials ? ggml_vk_rms_num_partials(ctx, dst) : 0;
-    vk_op_binary_push_constants bin = ggml_vk_rms_norm_push_constants(src0, src1, dst, op_params[0], num_partials);
-
-    if (ctx->fused_rms_norm_mode == RMS_NORM_MUL_ROPE ||
-        ctx->fused_rms_norm_mode == RMS_NORM_MUL_ROPE_VIEW_SET_ROWS) {
-        static constexpr uint32_t max_tensors = 7;
-        const ggml_tensor *tensors[max_tensors] {};
-
-        ggml_tensor *rms = cgraph->nodes[node_idx + 0];
-        ggml_tensor *mul = cgraph->nodes[node_idx + 1];
-        ggml_tensor *rope = cgraph->nodes[node_idx + 2];
-
-        ggml_tensor *other_src = mul->src[0] == rms ? mul->src[1] : mul->src[0];
-
-        bool do_set_rows = ctx->fused_rms_norm_mode == RMS_NORM_MUL_ROPE_VIEW_SET_ROWS;
-        GGML_ASSERT(ctx->num_additional_fused_ops == (do_set_rows ? 4 : 2));
-
-        tensors[0] = rms->src[0];
-        tensors[1] = other_src;
-        // Binding 2 is unused.
-        tensors[3] = rope->src[1]; // pos
-        tensors[4] = rope->src[2]; // ff
-        ggml_tensor * rope_dst = cgraph->nodes[node_idx + ctx->num_additional_fused_ops];
-        tensors[5] = rope_dst;
-        tensors[6] = do_set_rows ? rope_dst->src[1] : nullptr;
-        const uint32_t set_rows_stride = do_set_rows ? tensors[5]->nb[1] / ggml_type_size(tensors[5]->type) : 0;
-
-        vk_op_rms_norm_mul_rope_push_constants pc;
-        pc.bin = bin;
-        pc.rope = ggml_vk_make_rope_constants(rope, rope->src[0], tensors[4] != nullptr, false, set_rows_stride);
-
-        const auto & pipelines = rms->src[0]->type == GGML_TYPE_BF16 ?
-            (tensors[5]->type == GGML_TYPE_F16 ? ctx->device->pipeline_rms_norm_mul_rope_bf16_f16 : ctx->device->pipeline_rms_norm_mul_rope_bf16_bf16) :
-            (tensors[5]->type == GGML_TYPE_F16 ? ctx->device->pipeline_rms_norm_mul_rope_f32_f16 : ctx->device->pipeline_rms_norm_mul_rope_f32_f32);
-        vk_pipeline pipeline = ggml_vk_rms_norm_pipeline(pipelines, src0->ne[0]);
-
-        ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
-
-        ggml_backend_vk_buffer_context * buf_ctx[max_tensors];
-        vk_buffer buf[max_tensors];
-        size_t offset[max_tensors];
-        bool uma[max_tensors];
-
-        for (uint32_t i = 0; i < max_tensors; ++i) {
-            if (!tensors[i]) {
-                // If any remaining descriptors are unused, just point them at src[0]
-                buf[i] = buf[0];
-                offset[i] = 0;
-                continue;
-            }
-            buf_ctx[i] = (ggml_backend_vk_buffer_context *)tensors[i]->buffer->context;
-            buf[i] = nullptr;
-            offset[i] = 0;
-            uma[i] = false;
-
-            if (ctx->device->uma) {
-                ggml_vk_host_get(ctx->device, tensors[i]->data, buf[i], offset[i]);
-                uma[i] = buf[i] != nullptr;
-            }
-            if (!uma[i]) {
-                buf[i] = buf_ctx[i]->dev_buffer;
-                offset[i] = vk_tensor_offset(tensors[i]) + tensors[i]->view_offs;
-            }
-            GGML_ASSERT(buf[i] != nullptr);
-        }
-
-        init_pushconst_tensor_offsets(ctx, pc.bin, src0, src1, nullptr, nullptr, dst);
-        // The RoPE input is in shared memory.
-        init_pushconst_tensor_offsets(ctx, pc.rope, nullptr, tensors[3], tensors[4], tensors[6], rope_dst);
-
-        const size_t alignment_mask = ctx->device->properties.limits.minStorageBufferOffsetAlignment - 1;
-        offset[0] &= ~alignment_mask;
-        offset[1] &= ~alignment_mask;
-        offset[3] &= ~alignment_mask;
-        offset[4] &= ~alignment_mask;
-        offset[5] &= ~alignment_mask;
-
-        std::array<uint32_t, 3> elements;
-        elements = { (uint32_t)rms->src[0]->ne[1], (uint32_t)rms->src[0]->ne[2], (uint32_t)rms->src[0]->ne[3] };
-        elements[1] = std::min(elements[1], ctx->device->properties.limits.maxComputeWorkGroupCount[1]);
-        elements[2] = std::min(elements[2], ctx->device->properties.limits.maxComputeWorkGroupCount[2]);
-
-        static_assert(max_tensors == 7);
-        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
-            {
-                ggml_vk_subbuffer(ctx, buf[0], offset[0]),
-                ggml_vk_subbuffer(ctx, buf[1], offset[1]),
-                ggml_vk_subbuffer(ctx, buf[2], offset[2]),
-                ggml_vk_subbuffer(ctx, buf[3], offset[3]),
-                ggml_vk_subbuffer(ctx, buf[4], offset[4]),
-                ggml_vk_subbuffer(ctx, buf[5], offset[5]),
-                ggml_vk_subbuffer(ctx, buf[6], offset[6]),
-            }, pc, elements);
-    } else {
-        GGML_ASSERT(ctx->fused_rms_norm_mode == RMS_NORM_MUL || ctx->fused_rms_norm_mode == RMS_NORM_COUNT);
-        ggml_vk_op_f32<vk_op_binary_push_constants>(ctx, subctx, src0, src1, nullptr, nullptr, dst, GGML_OP_RMS_NORM, std::move(bin));
-    }
-
-    ggml_vk_rms_norm_finish(ctx, src0);
-}
-
 void ggml_vk_rms_norm_back(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
     float * op_params = (float *)dst->op_params;
     ggml_vk_op_f32<vk_op_push_constants>(ctx, subctx, src0, src1, nullptr, nullptr, dst, GGML_OP_RMS_NORM_BACK, { (uint32_t)src0->ne[0], (uint32_t)ggml_nrows(src0), op_params[0], 0.0f, 0.0f, 0.0f });
@@ -16828,10 +16644,23 @@ bool ggml_vk_build_graph(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, in
         // the written/read lists. Source nodes are only checked against the written list.
         // For all fused ops, check if the destination node or any of the source
         // nodes require synchronization.
+        // A copy of the MoE cache (ggml_internal_cache_fill) writes rows of its second source that only the nodes
+        // which take its result read, and its result is its first source in place. So it is not a write to its
+        // result, and only a node that takes the result of a pending copy (also through views) follows the copies:
+        // the nodes between read the other rows while the rows are copied. A copy only passes its list on.
+        const bool is_cache_fill = ggml_vk_internal_op_is_cache_fill(node);
+
+        // The other internal ops of the cache update tensors of its state that are sources, in place.
+        const uint32_t src_write_mask = ggml_vk_internal_op_src_write_mask(node);
+        for (uint32_t j = 0; j < GGML_MAX_SRC && !need_sync; ++j) {
+            need_sync = (src_write_mask & (1u << j)) &&
+                (ggml_vk_overlaps_unsynced(node->src[j], ctx->unsynced_nodes_read) || ggml_vk_overlaps_unsynced(node->src[j], ctx->unsynced_nodes_written));
+        }
+
         for (int32_t i = 0; i < ctx->num_additional_fused_ops + 1 && !need_sync; ++i) {
             const ggml_tensor *cur_node = cgraph->nodes[node_idx + i];
             // If the node actually writes to memory, then check if it needs to sync
-            if (ctx->fused_ops_write_mask & (1 << i)) {
+            if ((ctx->fused_ops_write_mask & (1 << i)) && !is_cache_fill) {
                 if (ggml_vk_overlaps_unsynced(cur_node, ctx->unsynced_nodes_read) || ggml_vk_overlaps_unsynced(cur_node, ctx->unsynced_nodes_written)) {
                     need_sync = true;
                     break;
@@ -16848,6 +16677,11 @@ bool ggml_vk_build_graph(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, in
                     need_sync = true;
                     break;
                 }
+                const auto & fills = ctx->unsynced_cache_fills;
+                if (!is_cache_fill && std::find(fills.begin(), fills.end(), ggml_vk_data_source(cur_node->src[j])) != fills.end()) {
+                    need_sync = true;
+                    break;
+                }
             }
         }
 
@@ -16858,6 +16692,7 @@ bool ggml_vk_build_graph(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, in
             ctx->unsynced_nodes_written.clear();
             ctx->unsynced_nodes_written_expensive.clear();
             ctx->unsynced_nodes_read.clear();
+            ctx->unsynced_cache_fills.clear();
             ggml_vk_sync_buffers(ctx, compute_ctx);
 
             if (vk_perf_logger_enabled && vk_perf_logger_concurrent) {
@@ -16866,12 +16701,19 @@ bool ggml_vk_build_graph(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, in
                 ggml_vk_sync_buffers(ctx, compute_ctx);
             }
         }
+        for (uint32_t j = 0; j < GGML_MAX_SRC; ++j) {
+            if (src_write_mask & (1u << j)) {
+                ctx->unsynced_nodes_written.push_back(node->src[j]);
+            }
+        }
         // Add all fused nodes to the unsynchronized lists.
         const bool expensive = ggml_vk_get_node_flops(node) > 0;
         for (int32_t i = 0; i < ctx->num_additional_fused_ops + 1; ++i) {
             const ggml_tensor *cur_node = cgraph->nodes[node_idx + i];
             // Multiple outputs could be written, e.g. in topk_moe. Add them all to the list.
-            if (ctx->fused_ops_write_mask & (1 << i)) {
+            if (is_cache_fill) {
+                ctx->unsynced_cache_fills.push_back(cur_node);
+            } else if (ctx->fused_ops_write_mask & (1 << i)) {
                 ctx->unsynced_nodes_written.push_back(cur_node);
                 if (expensive) {
                     ctx->unsynced_nodes_written_expensive.push_back(cur_node);
@@ -17058,7 +16900,7 @@ bool ggml_vk_build_graph(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, in
 
         break;
     case GGML_OP_RMS_NORM:
-        ggml_vk_rms_norm(ctx, compute_ctx, cgraph, node_idx, (float *)node->op_params);
+        ggml_vk_rms_norm(ctx, compute_ctx, src0, node);
         break;
     case GGML_OP_RMS_NORM_BACK:
         ggml_vk_rms_norm_back(ctx, compute_ctx, src0, src1, node);
@@ -17307,8 +17149,11 @@ bool ggml_vk_build_graph(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, in
         break;
 
     case GGML_OP_CUSTOM:
-        GGML_ASSERT(ggml_vk_is_top_k_rows(node));
-        ggml_vk_top_k_rows(ctx, compute_ctx, node);
+        if (ggml_vk_is_top_k_rows(node)) {
+            ggml_vk_top_k_rows(ctx, compute_ctx, node);
+        } else {
+            ggml_vk_op_internal(ctx, compute_ctx, node);
+        }
 
         break;
 
@@ -17461,6 +17306,7 @@ void ggml_vk_graph_cleanup(ggml_backend_vk_context * ctx) {
     ctx->unsynced_nodes_written.clear();
     ctx->unsynced_nodes_written_expensive.clear();
     ctx->unsynced_nodes_read.clear();
+    ctx->unsynced_cache_fills.clear();
     ctx->prealloc_x_need_sync = ctx->prealloc_y_need_sync = ctx->prealloc_split_k_need_sync = false;
 
     ggml_vk_command_pool_cleanup(ctx->device, ctx->compute_cmd_pool);
@@ -18244,98 +18090,6 @@ bool ggml_vk_can_fuse_hc_post_sigmoid_gate(const struct ggml_cgraph * cgraph, in
            ggml_are_same_shape(sigmoid->src[0], scale_out);
 }
 
-bool ggml_vk_can_fuse(const ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops) {
-    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL) {
-        return ggml_vk_can_fuse_unary_mul_pair(cgraph, node_idx);
-    }
-
-    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
-        return false;
-    }
-
-    const ggml_tensor * base = cgraph->nodes[node_idx];
-    if ((base->op == GGML_OP_MUL_MAT && base->src[2] != nullptr) ||
-        (base->op == GGML_OP_MUL_MAT_ID && base->src[3] != nullptr)) {
-        return false;
-    }
-
-    if ((ops.size() == 2 || ops.size() == 3 || ops.size() == 4) &&
-        ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
-        // additional constraints specific to this fusion
-        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
-        const ggml_tensor *mul = cgraph->nodes[node_idx + 1];
-
-        const ggml_type t = rms_norm->type;
-        if (t == GGML_TYPE_F32) {
-            if (mul->src[0]->type != GGML_TYPE_F32 ||
-                mul->src[1]->type != GGML_TYPE_F32 ||
-                mul->type != GGML_TYPE_F32) {
-                return false;
-            }
-        } else if (t == GGML_TYPE_BF16) {
-            // bf16 activations, f32 weights
-            if (mul->src[0] != rms_norm ||
-                mul->src[1]->type != GGML_TYPE_F32 ||
-                mul->type != GGML_TYPE_BF16) {
-                return false;
-            }
-            if (ops.size() >= 3 && ops.begin()[2] != GGML_OP_ADD && ops.begin()[2] != GGML_OP_ROPE) {
-                return false;
-            }
-        } else {
-            return false;
-        }
-        // if rms_norm is the B operand, then we don't handle broadcast
-        if (rms_norm == mul->src[1] &&
-            !ggml_are_same_shape(mul->src[0], rms_norm)) {
-            return false;
-        }
-        // rms_norm shader assumes contiguous rows
-        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
-            return false;
-        }
-
-        if (ops.size() >= 3 && ops.begin()[2] == GGML_OP_ADD) {
-            const ggml_tensor *add = cgraph->nodes[node_idx + 2];
-            const ggml_tensor *residual = add->src[0] == mul ? add->src[1] : add->src[0];
-            if (add->src[0] != mul && add->src[1] != mul) {
-                return false;
-            }
-            if ((residual->type != GGML_TYPE_F32 && residual->type != t) || add->type != t ||
-                !ggml_are_same_shape(add, residual) || !ggml_is_contiguous(residual) ||
-                !ggml_is_contiguous(add) || get_misalign_bytes(ctx, residual) != 0) {
-                return false;
-            }
-
-            const ggml_tensor *dst = add;
-            if (ops.size() == 4) {
-                if (ops.begin()[3] != GGML_OP_MUL) {
-                    return false;
-                }
-
-                const ggml_tensor *post_mul = cgraph->nodes[node_idx + 3];
-                const ggml_tensor *scale = post_mul->src[0] == add ? post_mul->src[1] : post_mul->src[0];
-                if (post_mul->src[0] != add && post_mul->src[1] != add) {
-                    return false;
-                }
-                // The shader reads data_e[0], so the final multiply must use a scalar.
-                if (scale->type != GGML_TYPE_F32 || post_mul->type != t ||
-                    ggml_nelements(scale) != 1 || !ggml_is_contiguous(post_mul) ||
-                    get_misalign_bytes(ctx, scale) != 0) {
-                    return false;
-                }
-                dst = post_mul;
-            }
-
-            if (get_misalign_bytes(ctx, dst) != 0) {
-                return false;
-            }
-        }
-    }
-
-    return true;
-}
-
 bool ggml_vk_can_fuse_ssm_conv(const struct ggml_cgraph * cgraph, int node_idx, int num_extra) {
     const ggml_tensor * conv = cgraph->nodes[node_idx];
     if (conv->op != GGML_OP_SSM_CONV) {
@@ -18666,32 +18420,6 @@ bool ggml_vk_can_fuse_rope_set_rows(ggml_backend_vk_context * ctx, const struct
     return true;
 }
 
-bool ggml_vk_can_fuse_rms_norm_set_rows(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph,
-                                               int node_idx) {
-    const ggml_tensor * rms = cgraph->nodes[node_idx];
-    const ggml_tensor * view = cgraph->nodes[node_idx + 1];
-    const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];
-
-    // The RMS kernel reads F32 and writes directly to the F32 or F16 SET_ROWS destination.
-    if (rms->src[0]->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 ||
-        (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) ||
-        set_rows->src[1]->type != GGML_TYPE_I64 || !ggml_is_contiguous(set_rows->src[1]) ||
-        set_rows->nb[0] != ggml_type_size(set_rows->type) || get_misalign_bytes(ctx, set_rows->src[1]) != 0) {
-        return false;
-    }
-    // As with the ROPE epilogue, each ne2 slice supplies one flattened row and ne3 is not encoded.
-    if (rms->ne[3] != 1 || !ggml_is_contiguous(rms->src[0]) || !ggml_is_contiguous(view)) {
-        return false;
-    }
-    if (view->ne[0] != rms->ne[0] * rms->ne[1] || view->ne[1] != rms->ne[2] ||
-        view->ne[2] != 1 || view->ne[3] != 1 ||
-        ggml_nelements(set_rows->src[1]) != rms->ne[2]) {
-        return false;
-    }
-
-    return true;
-}
-
 bool ggml_vk_can_fuse_snake(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx) {
     GGML_UNUSED(ctx);
     if (!ggml_can_fuse(cgraph, node_idx, snake_pattern)) {
@@ -18770,52 +18498,6 @@ bool ggml_vk_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b, bool
     return false;
 }
 
-bool ggml_vk_can_fuse_rms_norm_mul_rope(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph,
-                                               int node_idx) {
-    const ggml_tensor *rms = cgraph->nodes[node_idx + 0];
-    const ggml_tensor *mul = cgraph->nodes[node_idx + 1];
-    const ggml_tensor *rope = cgraph->nodes[node_idx + 2];
-
-    const int mode = ((const int32_t *) rope->op_params)[2];
-
-    if ((rms->type != GGML_TYPE_F32 && rms->type != GGML_TYPE_BF16) || mul->type != rms->type) {
-        return false;
-    }
-
-    // the shader multiplies the f32 weight in f32
-    {
-        const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
-        if (w == nullptr || w->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(w)) {
-            return false;
-        }
-    }
-
-    // noncontig tensors aren't tested, and don't seem common in practice
-    if (!ggml_is_contiguous(rms) ||
-        !ggml_is_contiguous(mul) ||
-        !ggml_is_contiguous(rope)) {
-        return false;
-    }
-
-    // only norm/neox/mrope/imrope are handled in the shader
-    if (mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_NORMAL &&
-        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
-        return false;
-    }
-
-    // shared memory size for passing data from mul->rope
-    if (mul->ne[0] > 1024) {
-        return false;
-    }
-
-    // conditions for pipeline creation
-    if (sizeof(vk_op_rms_norm_mul_rope_push_constants) > ctx->device->properties.limits.maxPushConstantsSize) {
-        return false;
-    }
-
-    return true;
-}
-
 uint32_t ggml_vk_fuse_multi_add(ggml_backend_vk_context * ctx, const struct ggml_cgraph * cgraph, int node_idx) {
 
     const ggml_tensor *first_node = cgraph->nodes[node_idx];
@@ -19257,7 +18939,6 @@ static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cg
         ctx->fused_topk_moe_scale = false;
         ctx->fused_topk_qsa = false;
         ctx->fused_hc_post_gate = false;
-        ctx->fused_rms_norm_mode = RMS_NORM_COUNT;
         ctx->fused_moe = VK_MOE_NONE;
         const char *fusion_string {};
         ctx->epilogue = nullptr;
@@ -19287,29 +18968,6 @@ static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cg
                 ctx->fused_moe = moe;
                 std::fill_n(op_srcs_fused_elementwise, moe_n + 1, false);
                 fusion_string = moe == VK_MOE_GATE_UP ? "MOE_GATE_UP" : "MOE_DOWN_SUM";
-            } else if (ggml_can_fuse_subgraph(cgraph, i, rms_norm_mul_rope_view_set_rows_pattern, { i + 4 }) &&
-                       ggml_check_edges(cgraph, i, rms_norm_mul_rope_view_set_rows_edges) &&
-                       // A second use would read an RMS_NORM or MUL result that the fused shader never stores.
-                       ggml_node_get_use_count(cgraph, i) == 1 && ggml_node_get_use_count(cgraph, i + 1) == 1 &&
-                       ggml_vk_can_fuse_rms_norm_mul_rope(ctx, cgraph, i) &&
-                       ggml_vk_can_fuse_rope_set_rows(ctx, cgraph, i + 2)) {
-                ctx->num_additional_fused_ops = 4;
-                ctx->fused_rms_norm_mode = RMS_NORM_MUL_ROPE_VIEW_SET_ROWS;
-                fusion_string = "RMS_NORM_MUL_ROPE_VIEW_SET_ROWS";
-                op_srcs_fused_elementwise[0] = false;
-                op_srcs_fused_elementwise[1] = false;
-                op_srcs_fused_elementwise[2] = false;
-                op_srcs_fused_elementwise[3] = false;
-                op_srcs_fused_elementwise[4] = false;
-            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }) &&
-                       ggml_vk_can_fuse_rms_norm_mul_rope(ctx, cgraph, i)) {
-                ctx->num_additional_fused_ops = 2;
-                ctx->fused_rms_norm_mode = RMS_NORM_MUL_ROPE;
-                fusion_string = "RMS_NORM_MUL_ROPE";
-                // rope is approximately elementwise - whole rows are done by a single workgroup and it's row-wise
-                op_srcs_fused_elementwise[0] = false;
-                op_srcs_fused_elementwise[1] = true;
-                op_srcs_fused_elementwise[2] = true;
             } else if (ggml_vk_can_fuse_hc_post_gate(cgraph, i)) {
                 ctx->num_additional_fused_ops = hc_post_gate_pattern.size() - 1;
                 ctx->fused_hc_post_gate = true;
@@ -19320,32 +18978,7 @@ static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cg
                 ctx->fused_hc_post_gate = true;
                 fusion_string = "HC_POST_SIGMOID_GATE";
                 std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, false);
-            } else if (ggml_vk_can_fuse(ctx, cgraph, i, rms_norm_mul_add_mul_pattern)) {
-                ctx->num_additional_fused_ops = 3;
-                ctx->fused_rms_norm_mode = RMS_NORM_MUL_ADD_MUL;
-                fusion_string = "RMS_NORM_MUL_ADD_MUL";
-                std::fill_n(op_srcs_fused_elementwise, 4, true);
-            } else if (ggml_vk_can_fuse(ctx, cgraph, i, rms_norm_mul_add_pattern)) {
-                ctx->num_additional_fused_ops = 2;
-                ctx->fused_rms_norm_mode = RMS_NORM_MUL_ADD;
-                fusion_string = "RMS_NORM_MUL_ADD";
-                std::fill_n(op_srcs_fused_elementwise, 3, true);
-            } else if (ggml_can_fuse_subgraph(cgraph, i, rms_norm_view_set_rows_pattern, { i + 2 }) &&
-                       ggml_check_edges(cgraph, i, rms_norm_view_set_rows_edges) &&
-                       ggml_vk_can_fuse_rms_norm_set_rows(ctx, cgraph, i)) {
-                ctx->num_additional_fused_ops = 2;
-                ctx->fused_rms_norm_mode = RMS_NORM_VIEW_SET_ROWS;
-                fusion_string = "RMS_NORM_VIEW_SET_ROWS";
-                std::fill_n(op_srcs_fused_elementwise, 3, false);
-            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
-                ctx->num_additional_fused_ops = 1;
-                ctx->fused_rms_norm_mode = RMS_NORM_MUL;
-                fusion_string = "RMS_NORM_MUL";
-                // rms_norm is not elementwise, but whole rows must be consumed and the scale factor computed before
-                // they are overwritten, and one workgroup per row. So close enough.
-                op_srcs_fused_elementwise[0] = true;
-                op_srcs_fused_elementwise[1] = true;
-            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL })) {
+            } else if (ggml_vk_can_fuse_unary_mul_pair(cgraph, i)) {
                 ctx->num_additional_fused_ops = 1;
                 switch (ggml_get_unary_op(cgraph->nodes[i])) {
                     case GGML_UNARY_OP_GELU:     fusion_string = "GELU_MUL";     break;
@@ -19502,7 +19135,6 @@ static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cg
                 ctx->fused_topk_moe_scale = false;
                 ctx->fused_topk_qsa = false;
                 ctx->fused_hc_post_gate = false;
-                ctx->fused_rms_norm_mode = RMS_NORM_COUNT;
                 ctx->fused_moe = VK_MOE_NONE;
                 fusion_string = nullptr;
             }
@@ -19796,18 +19428,6 @@ void ggml_vk_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * graph,
             continue;
         }
 
-        if (keep_pattern(rms_norm_mul_add_mul_pattern)) {
-            continue;
-        }
-        if (keep_pattern(rms_norm_mul_add_pattern)) {
-            continue;
-        }
-        if (keep_pattern(rms_norm_mul_rope_view_set_rows_pattern)) {
-            continue;
-        }
-        if (keep_pattern(rms_norm_view_set_rows_pattern)) {
-            continue;
-        }
         if (keep_pattern(rope_view_set_rows_pattern)) {
             continue;
         }
@@ -19882,10 +19502,6 @@ void ggml_vk_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * graph,
                 match_pattern(topk_moe_late_softmax, j) ||
                 match_pattern(snake_pattern, j) ||
                 in_qsa_pattern(j) ||
-                match_pattern(rms_norm_mul_add_mul_pattern, j) ||
-                match_pattern(rms_norm_mul_add_pattern, j) ||
-                match_pattern(rms_norm_mul_rope_view_set_rows_pattern, j) ||
-                match_pattern(rms_norm_view_set_rows_pattern, j) ||
                 match_pattern(rope_view_set_rows_pattern, j) ||
                 match_pattern(hc_post_gate_pattern, j) ||
                 match_pattern(hc_post_sigmoid_gate_pattern, j)) {
@@ -20367,14 +19983,15 @@ static bool ggml_backend_vk_device_supports_op(ggml_backend_dev_t dev, const ggm
     ggml_backend_vk_device_context * ctx = (ggml_backend_vk_device_context *)dev->context;
     const vk_device& device = ggml_vk_get_device(ctx->device);
 
-    const bool uses_bda = (op->op == GGML_OP_IM2COL || op->op == GGML_OP_IM2COL_3D) &&
+    const bool uses_bda = (op->op == GGML_OP_IM2COL || op->op == GGML_OP_IM2COL_3D ||
+                           (op->op == GGML_OP_CUSTOM && !ggml_vk_is_top_k_rows(op))) &&
                           device->shader_int64 && device->buffer_device_address;
 
     auto const & tensor_size_supported = [&](size_t tensor_size) {
         if (tensor_size > device->max_buffer_size) {
             return false;
         }
-        // For im2col shaders using BDA, maxStorageBufferRange limit doesn't apply.
+        // For im2col and internal op shaders using BDA, maxStorageBufferRange limit doesn't apply.
         // If shader64BitIndexing is enabled, maxStorageBufferRange limit doesn't apply.
         if (!uses_bda && !device->shader_64b_indexing) {
             if (tensor_size > device->properties.limits.maxStorageBufferRange) {
@@ -20997,9 +20614,11 @@ static bool ggml_backend_vk_device_supports_op(ggml_backend_dev_t dev, const ggm
             }
         case GGML_OP_CUSTOM:
             {
-                // Only the internal op ggml_internal_top_k_rows. Its builder checks the types, n_group and the grouped
-                // list size.
-                if (!ggml_vk_is_top_k_rows(op) || device->pipeline_top_k_rows[0] == nullptr) {
+                if (!ggml_vk_is_top_k_rows(op)) {
+                    return ggml_vk_internal_op_supported(device, op);
+                }
+                // The builder of ggml_internal_top_k_rows checks the types, n_group and the grouped list size.
+                if (device->pipeline_top_k_rows[0] == nullptr) {
                     return false;
                 }
                 const ggml_tensor * top_k = op->src[0];
@@ -21733,7 +21352,7 @@ std::string vk_perf_logger::get_node_fusion_name(const ggml_tensor * node, const
             " (" << node->src[0]->ne[0] << "," << node->src[0]->ne[1] << "," << node->src[0]->ne[2] << "," << node->src[0]->ne[3] << ")";
         return name.str();
     }
-    return fusion_str + ggml_op_name(node->op);
+    return fusion_str + (node->op == GGML_OP_CUSTOM ? ggml_op_desc(node) : ggml_op_name(node->op));
 }
 
 ggml_backend_vk_buffer_context::~ggml_backend_vk_buffer_context() {
diff --git src/ggml-vulkan/vulkan-shaders/cache_assign.comp src/ggml-vulkan/vulkan-shaders/cache_assign.comp
new file mode 100644
index 00000000..42af8abd
--- /dev/null
+++ src/ggml-vulkan/vulkan-shaders/cache_assign.comp
@@ -0,0 +1,158 @@
+#version 450
+
+// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer, as cache_assign in ggml-cuda/internal-ops.cu
+// one workgroup, the list updates are serial
+
+#include "cache_lru.glsl"
+
+#define MAX_EXPERT 1024
+#define MAX_CLASS  32
+#define INT64_MAX  0x7fffffffffffffffL
+
+shared int s_slot [MAX_EXPERT]; // slot of each selected expert, -1 if a miss without a slot yet
+shared int s_first[MAX_EXPERT]; // 1 + index of the expert in s_uniq, 0 if not selected
+shared int s_ids  [MAX_IDS];
+shared int s_uniq [MAX_IDS];    // selected experts in the order of their first use
+shared int s_pos  [MAX_IDS];    // index in ids of the first use
+shared int s_class[MAX_IDS];    // class of each miss
+shared int s_copy [MAX_IDS];    // 1 if the expert got a slot in this lookup
+shared int s_miss [MAX_IDS];    // misses, as indices in s_uniq
+shared int s_n_uniq;
+
+// the victim candidate of each class list
+shared int     v_slot [MAX_CLASS];
+shared int64_t v_score[MAX_CLASS]; // -1 if none
+
+// search list c from slot s for an empty slot or the least recently used slot that is not selected by this layer
+void cache_find_victim(const int c, int s) {
+    int key = -1;
+    for (; s >= 0; s = NEXT(s)) {
+        key = KEY(s);
+        const int e = key - p.layer*p.n_expert;
+        if (e < 0 || e >= p.n_expert || s_first[e] == 0) {
+            break;
+        }
+    }
+    v_slot[c] = s;
+    if (s < 0) {
+        v_score[c] = -1;
+    } else if (key < 0) {
+        v_score[c] = INT64_MAX;
+    } else {
+        // age/2^class, times 2^(n_class - 1)
+        v_score[c] = (p.clock.v[key / p.n_expert] - p.last_use.v[key]) << (p.n_class - 1 - c);
+    }
+}
+
+void main() {
+    const int tid     = int(gl_LocalInvocationID.x);
+    const int map_off = p.layer*p.n_expert;
+
+    for (int e = tid; e < p.n_expert; e += BLOCK_SIZE) {
+        s_first[e] = 0;
+    }
+    barrier();
+
+    for (int i = tid; i < p.n_ids; i += BLOCK_SIZE) {
+        s_ids[i] = p.ids.v[i];
+    }
+    barrier();
+
+    if (tid == 0) {
+        int n = 0;
+        for (int i = 0; i < p.n_ids; ++i) {
+            const int e = s_ids[i];
+            if (s_first[e] == 0) {
+                s_uniq[n] = e;
+                s_pos[n]  = i;
+                s_copy[n] = 0;
+                s_first[e] = ++n;
+            }
+        }
+        s_n_uniq = n;
+    }
+    barrier();
+
+    // the CRF of the misses, the hits are left to cache_book
+    for (int k = tid; k < s_n_uniq; k += BLOCK_SIZE) {
+        const int e = s_uniq[k];
+        const int s = p.map.v[map_off + e];
+        s_slot[e] = s;
+        if (s < 0) {
+            s_class[k] = cache_class(cache_use(map_off + e));
+        }
+    }
+    if (tid < p.n_class) {
+        cache_find_victim(tid, HEAD(tid));
+    }
+    barrier();
+
+    if (tid == 0) {
+        int n_hit  = 0;
+        int n_miss = 0;
+        for (int k = 0; k < s_n_uniq; ++k) {
+            const int s = s_slot[s_uniq[k]];
+            if (s >= 0) {
+                LOG_EXPERT(n_hit) = s_uniq[k];
+                LOG_SLOT(n_hit)   = s;
+                n_hit++;
+                continue;
+            }
+            // the misses in expert order, so that consecutive experts often get consecutive slots
+            int j = n_miss++;
+            for (; j > 0 && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
+                s_miss[j] = s_miss[j - 1];
+            }
+            s_miss[j] = k;
+        }
+
+        for (int i = 0; i < n_miss; ++i) {
+            // the max score, the lower class on ties
+            int c = 0;
+            for (int j = 1; j < p.n_class; ++j) {
+                if (v_score[j] > v_score[c]) {
+                    c = j;
+                }
+            }
+            const int v = v_slot[c];
+            if (v < 0) {
+                break;
+            }
+            const int k    = s_miss[i];
+            const int e    = s_uniq[k];
+            const int old  = KEY(v);
+            const int next = NEXT(v);
+            if (old >= 0) {
+                p.map.v[old] = -1;
+            } else {
+                NFILL += 1;
+            }
+            KEY(v)               = map_off + e;
+            p.map.v[map_off + e] = v;
+            s_slot[e]            = v;
+            s_copy[k]            = 1;
+            cache_move(v, s_class[k]);
+            LOG_EXPERT(n_hit + i) = e;
+            LOG_SLOT(n_hit + i)   = v;
+
+            // the slots before v are selected by this layer, the candidates of the other lists stay
+            cache_find_victim(c, next);
+        }
+
+        LOG(0) = n_hit;
+        LOG(1) = n_miss;
+        LOG(2) = p.n_tokens;
+    }
+    barrier();
+
+    for (int i = tid; i < p.n_ids; i += BLOCK_SIZE) {
+        const int  e      = s_ids[i];
+        const int  s      = s_slot[e];
+        const int  k      = s_first[e] - 1;
+        const bool copied = s_copy[k] != 0;
+        p.dst.v[i]             = s;
+        p.dst.v[p.n_ids + i]   = copied && s_pos[k] == i ? e : -1;
+        p.dst.v[2*p.n_ids + i] = copied ? -1 : s;
+        p.dst.v[3*p.n_ids + i] = copied ? s : -1;
+    }
+}
diff --git src/ggml-vulkan/vulkan-shaders/cache_book.comp src/ggml-vulkan/vulkan-shaders/cache_book.comp
new file mode 100644
index 00000000..7e7e94e1
--- /dev/null
+++ src/ggml-vulkan/vulkan-shaders/cache_book.comp
@@ -0,0 +1,36 @@
+#version 450
+
+// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, as cache_book in ggml-cuda/internal-ops.cu:
+// the CRF and the promotion of the hits, then the misses again, the clock and the counters
+
+#include "cache_lru.glsl"
+
+shared int s_slot [MAX_IDS];
+shared int s_class[MAX_IDS];
+
+void main() {
+    const int tid    = int(gl_LocalInvocationID.x);
+    const int n_hit  = LOG(0);
+    const int n_miss = LOG(1);
+    const int n      = n_hit + n_miss;
+
+    for (int k = tid; k < n; k += BLOCK_SIZE) {
+        const int key = p.layer*p.n_expert + LOG_EXPERT(k);
+        s_slot[k]  = LOG_SLOT(k);
+        s_class[k] = cache_class(k < n_hit ? cache_use(key) : p.crf.v[key]);
+    }
+    barrier();
+
+    // the list updates are serial
+    if (tid == 0) {
+        for (int k = 0; k < n; ++k) {
+            cache_move(s_slot[k], s_class[k]);
+        }
+        p.clock.v[p.layer]       += int64_t(LOG(2));
+        p.clock.v[p.n_layer + 0] += int64_t(n_hit);
+        p.clock.v[p.n_layer + 1] += int64_t(n_miss);
+        LOG(0) = 0;
+        LOG(1) = 0;
+        LOG(2) = 0;
+    }
+}
diff --git src/ggml-vulkan/vulkan-shaders/cache_fill.comp src/ggml-vulkan/vulkan-shaders/cache_fill.comp
new file mode 100644
index 00000000..a773213f
--- /dev/null
+++ src/ggml-vulkan/vulkan-shaders/cache_fill.comp
@@ -0,0 +1,55 @@
+#version 450
+
+#extension GL_EXT_buffer_reference : require
+#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
+
+// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor, as cache_fill in ggml-cuda/internal-ops.cu
+// few workgroups: the source is read over the bus, more loads in flight do not make it faster
+
+#define BLOCK_SIZE 256
+
+layout(local_size_x = BLOCK_SIZE, local_size_y = 1, local_size_z = 1) in;
+
+layout(push_constant) uniform parameter {
+    uint64_t fills;    // I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
+    uint64_t host;
+    uint64_t rows;
+    uint64_t row_size; // in bytes
+    uint     n;
+    uint     n_unit;   // units of a row
+} p;
+
+layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer I32 { int v[]; };
+layout(buffer_reference, std430, buffer_reference_align = UNIT_SIZE) buffer UNITS { UNIT v[]; };
+
+void main() {
+    I32 fills = I32(p.fills);
+
+    const uint i0 = gl_WorkGroupID.x*BLOCK_SIZE + gl_LocalInvocationID.x;
+    const uint di = gl_NumWorkGroups.x*BLOCK_SIZE;
+
+    for (uint k = 0; k < p.n; ++k) {
+        const int src_row = fills.v[p.n + k];
+        if (src_row < 0) {
+            continue;
+        }
+        UNITS src = UNITS(p.host + uint64_t(src_row)*p.row_size);
+        UNITS dst = UNITS(p.rows + uint64_t(fills.v[k])*p.row_size);
+
+        uint i = i0;
+        // several loads in flight
+        for (; i + 3*di < p.n_unit; i += 4*di) {
+            const UNIT a = src.v[i + 0*di];
+            const UNIT b = src.v[i + 1*di];
+            const UNIT c = src.v[i + 2*di];
+            const UNIT d = src.v[i + 3*di];
+            dst.v[i + 0*di] = a;
+            dst.v[i + 1*di] = b;
+            dst.v[i + 2*di] = c;
+            dst.v[i + 3*di] = d;
+        }
+        for (; i < p.n_unit; i += di) {
+            dst.v[i] = src.v[i];
+        }
+    }
+}
diff --git src/ggml-vulkan/vulkan-shaders/cache_lru.glsl src/ggml-vulkan/vulkan-shaders/cache_lru.glsl
new file mode 100644
index 00000000..342e1d43
--- /dev/null
+++ src/ggml-vulkan/vulkan-shaders/cache_lru.glsl
@@ -0,0 +1,93 @@
+// the state of the MoE expert cache, see ggml-cuda/internal-ops.cu for its tensors and tests/test-moe-cache-ops.cpp for a reference
+// all of it is read through buffer device addresses
+
+#extension GL_EXT_buffer_reference : require
+#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
+
+#define BLOCK_SIZE 256
+#define MAX_IDS    256
+
+layout(local_size_x = BLOCK_SIZE, local_size_y = 1, local_size_z = 1) in;
+
+layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32 { int     v[]; };
+layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float   v[]; };
+layout(buffer_reference, std430, buffer_reference_align = 8) buffer I64 { int64_t v[]; };
+
+layout(push_constant) uniform parameter {
+    I32 ids;      // [n_ids], only for cache_assign
+    I32 dst;      // [n_ids, 4], only for cache_assign
+    I32 map;      // only for cache_assign
+    I32 lru;
+    F32 crf;
+    I64 last_use;
+    I64 clock;
+    F32 decay;
+    int layer;
+    int n_slots;
+    int n_expert;
+    int n_layer;
+    int n_class;
+    int n_decay;
+    int n_ids;    // only for cache_assign
+    int n_tokens; // only for cache_assign
+} p;
+
+// lru: key, prev, next and class of each slot, head and tail of each class list, the slots in use,
+// then the log of the last assign: hits, misses, tokens, then (expert, slot) of each hit and of each miss
+#define KEY(s)  p.lru.v[(s)]
+#define PREV(s) p.lru.v[p.n_slots + (s)]
+#define NEXT(s) p.lru.v[2*p.n_slots + (s)]
+#define LIST(s) p.lru.v[3*p.n_slots + (s)]
+#define HEAD(c) p.lru.v[4*p.n_slots + (c)]
+#define TAIL(c) p.lru.v[4*p.n_slots + p.n_class + (c)]
+#define NFILL   p.lru.v[4*p.n_slots + 2*p.n_class]
+#define LOG(i)  p.lru.v[4*p.n_slots + 2*p.n_class + 1 + (i)]
+#define LOG_EXPERT(k) LOG(3 + 2*(k))
+#define LOG_SLOT(k)   LOG(3 + 2*(k) + 1)
+
+void cache_move(const int s, const int c) {
+    const int from = LIST(s);
+    if (from == c && s == TAIL(from)) {
+        return;
+    }
+    const int ps = PREV(s);
+    const int ns = NEXT(s);
+    if (ps >= 0) {
+        NEXT(ps) = ns;
+    } else {
+        HEAD(from) = ns;
+    }
+    if (ns >= 0) {
+        PREV(ns) = ps;
+    } else {
+        TAIL(from) = ps;
+    }
+    const int t = TAIL(c);
+    PREV(s) = t;
+    NEXT(s) = -1;
+    if (t >= 0) {
+        NEXT(t) = s;
+    } else {
+        HEAD(c) = s;
+    }
+    TAIL(c) = s;
+    LIST(s) = c;
+}
+
+// returns the new CRF
+float cache_use(const int key) {
+    const int64_t now = p.clock.v[p.layer];
+    const int64_t d   = now - p.last_use.v[key];
+    const float   crf = fma(p.crf.v[key], d < int64_t(p.n_decay) ? p.decay.v[int(d)] : 0.0f, 1.0f);
+    p.crf.v[key]      = crf;
+    p.last_use.v[key] = now;
+    return crf;
+}
+
+int cache_class(const float crf) {
+    int c = 0;
+    for (int i = 1; i < p.n_class; ++i) {
+        c += crf >= p.decay.v[p.n_decay + i] ? 1 : 0;
+    }
+    return c;
+}
diff --git src/ggml-vulkan/vulkan-shaders/generic_binary_head.glsl src/ggml-vulkan/vulkan-shaders/generic_binary_head.glsl
index 6e8cea6d..90979562 100644
--- src/ggml-vulkan/vulkan-shaders/generic_binary_head.glsl
+++ src/ggml-vulkan/vulkan-shaders/generic_binary_head.glsl
@@ -2,9 +2,6 @@
 #extension GL_EXT_control_flow_attributes : require
 
 #include "utils.glsl"
-#if RMS_NORM_ROPE_FUSION
-#include "rope_params.glsl"
-#endif
 
 layout (push_constant) uniform parameter
 {
@@ -14,16 +11,12 @@ layout (push_constant) uniform parameter
     uint ne20; uint ne21; uint ne22; uint ne23; uint nb20; uint nb21; uint nb22; uint nb23;
     uint misalign_offsets;
     float param1; float param2; int param3;
-#if RMS_NORM_ROPE_FUSION
-    rope_params rope;
-#endif
 #ifdef EPILOGUE
     // element offsets into the tensors a generated epilogue reads and writes (see store_hook.glsl)
     uint epilogue_offs[EPILOGUE_NUM_SLOTS];
 #endif
 } p;
 
-#if !RMS_NORM_ROPE_FUSION
 layout (binding = 0) readonly buffer A {A_TYPE data_a[];};
 #if defined(A_TYPE_PACKED16)
 layout (binding = 0) readonly buffer A_PACKED16 {A_TYPE_PACKED16 data_a_packed16[];};
@@ -34,7 +27,6 @@ layout (binding = 0) readonly buffer A_PACKED32 {A_TYPE_PACKED32 data_a_packed32
 
 layout (binding = 1) readonly buffer B {B_TYPE data_b[];};
 layout (binding = 2) writeonly buffer D {D_TYPE data_d[];};
-#endif
 
 // true if src0/src1 are the same shape and the indices can be reused without additional modulus
 layout(constant_id = 0) const bool norepeat = false;
diff --git src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp
index 0e161191..989ce36a 100644
--- src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp
+++ src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp
@@ -100,7 +100,7 @@ layout (constant_id = 10) const uint WARP = 32;
 layout (constant_id = 11) const uint DEVICE_ARCH = 0; // vk_device_architecture (ggml-vulkan.cpp)
 layout (constant_id = 12) const bool USE_MAGIC_BIAS = true;
 #define VK_ARCH_AMD_RDNA4 5u
-#define VK_ARCH_INTEL_XE2 7u
+#define VK_ARCH_INTEL_XE2 10u
 
 const bool XE2 = DEVICE_ARCH == VK_ARCH_INTEL_XE2;
 
diff --git src/ggml-vulkan/vulkan-shaders/rms_norm.comp src/ggml-vulkan/vulkan-shaders/rms_norm.comp
index e77dc7ec..8464a9b4 100644
--- src/ggml-vulkan/vulkan-shaders/rms_norm.comp
+++ src/ggml-vulkan/vulkan-shaders/rms_norm.comp
@@ -1,70 +1,25 @@
 #version 450
 
-#include "generic_binary_head.glsl"
-#include "types.glsl"
+#include "rms_norm_head.glsl"
 
-#extension GL_EXT_control_flow_attributes : enable
 #if USE_SUBGROUP_ADD
 #extension GL_KHR_shader_subgroup_basic : require
 #extension GL_KHR_shader_subgroup_arithmetic : require
 #endif
 
-layout (constant_id = 3) const int BLOCK_SIZE = 512;
+layout (constant_id = 0) const int BLOCK_SIZE = 512;
 // false: loop with a runtime count instead of instantiating rms_norm() for fixed counts
-layout (constant_id = 4) const bool UNROLL = true;
-layout(local_size_x_id = 3, local_size_y = 1, local_size_z = 1) in;
-
-#if RMS_NORM_ROPE_FUSION
-
-layout (binding = 0) readonly buffer A {A_TYPE data_a[];};
-layout (binding = 1) readonly buffer B {B_TYPE data_b[];};
-
-// data is passed from rms_norm -> rope through shared memory.
-// rms_norm calls this data_d, rope calls this rope_data_a.
-// Binding 2 is not used
-// host picks a block size such that ncols <= 2*BLOCK_SIZE
-shared FLOAT_TYPE rope_data_a[2*BLOCK_SIZE];
-#define data_d rope_data_a
-
-layout (binding = 3) readonly buffer R_Y {int rope_data_pos[];};
-layout (binding = 4) readonly buffer R_Z {float rope_data_ff[];};
-layout (binding = 5) writeonly buffer R_D {ROPE_D_TYPE rope_data_d[];};
-layout (binding = 6) readonly buffer R_I {uvec2 rope_data_i[];}; // indices for set_rows
-
-#include "rope_params.glsl"
-// rope reads the shared-memory norm output, which is always FLOAT_TYPE regardless of the input type
-#define ROPE_LOAD(x) float(x)
-#include "rope_funcs.glsl"
-
-#define GGML_ROPE_TYPE_NORMAL 0
-#define GGML_ROPE_TYPE_NEOX   2
-#define GGML_ROPE_TYPE_MROPE  8
-#define GGML_ROPE_TYPE_VISION 24
-#define GGML_ROPE_TYPE_IMROPE 40
-
-#elif RMS_NORM_ADD_FUSION
-
-layout (binding = 3) readonly buffer C {C_TYPE data_c[];};
-layout (binding = 4) readonly buffer E {float data_e[];};
-
-#elif RMS_NORM_SET_ROWS_FUSION
-
-layout (binding = 3) readonly buffer I {uvec2 data_i[];};
-
-#endif
-
-#define STORE_DEFAULT(idx, v) data_d[get_doffset() + (idx)] = FLOAT_TO_D(v)
-#include "store_hook.glsl"
-
-layout (constant_id = 1) const bool do_multiply = false;
-#if RMS_NORM_ADD_FUSION
-layout (constant_id = 2) const bool do_post_multiply = false;
-#endif
+layout (constant_id = 1) const bool UNROLL = true;
+layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
 
 shared FLOAT_TYPE sumsh[BLOCK_SIZE];
 
 void rms_norm(uint num_iters) {
+#ifdef EPILOGUE_ROW_SIZE
+    const uint ncols     = EPILOGUE_ROW_SIZE;
+#else
     const uint ncols     = p.ne00;
+#endif
     const uint nrows     = gl_NumWorkGroups.x;
     const uint nchannels = p.ne02;
     const uint nsamples  = p.ne03;
@@ -81,25 +36,10 @@ void rms_norm(uint num_iters) {
         for (uint channel = gl_WorkGroupID.y; channel < nchannels; channel += gl_NumWorkGroups.y) {
             barrier();
 
-            uint32_t a_offset = samp*stride_sample + channel*stride_channel + row*stride_row + get_aoffset();
-            uint32_t b_offset = src1_idx(0, row, channel, samp) + get_boffset();
-#if RMS_NORM_ROPE_FUSION
-            // Per-row offset in shared memory
-            uint32_t d_offset = 0;
-#elif RMS_NORM_SET_ROWS_FUSION
-            uint32_t d_offset = data_i[channel].x*p.nb21 + row*ncols + get_doffset();
-#else
-            uint32_t d_offset = ((samp*nchannels + channel)*nrows + row)*ncols + get_doffset();
-#endif
+            const uint a_offset = samp*stride_sample + channel*stride_channel + row*stride_row + p.a_offset;
+            const uint d_offset = ((samp*nchannels + channel)*nrows + row)*ncols;
             FLOAT_TYPE sum = FLOAT_TYPE(0.0f); // partial sum for thread in warp
 
-#if RMS_NORM_ROPE_FUSION
-            for (uint col = tid; col < ncols; col += BLOCK_SIZE) {
-                // The min clamp is a workaround for an Nvidia compiler bug
-                const FLOAT_TYPE xi = FLOAT_TYPE(A_TO_FLOAT(data_a[a_offset + min(col, ncols - 1)]));
-                sum += xi * xi;
-            }
-#else
             [[unroll]] for (uint col = tid, idx = 0; idx < num_iters; col += BLOCK_SIZE, ++idx) {
                 FLOAT_TYPE xi = FLOAT_TYPE(0);
                 if (col < ncols) {
@@ -107,7 +47,6 @@ void rms_norm(uint num_iters) {
                 }
                 sum += xi * xi;
             }
-#endif
 
             #if USE_SUBGROUP_ADD
                 sum = subgroupAdd(sum);
@@ -143,76 +82,20 @@ void rms_norm(uint num_iters) {
             #endif
 
             const FLOAT_TYPE mean = sum / FLOAT_TYPE(ncols);
-            const FLOAT_TYPE scale = inversesqrt(mean + FLOAT_TYPE(p.param1));
+            const FLOAT_TYPE scale = inversesqrt(mean + FLOAT_TYPE(p.eps));
 
-#if RMS_NORM_ROPE_FUSION
-            for (uint col = tid; col < ncols; col += BLOCK_SIZE) {
-                // The min clamp is a workaround for an Nvidia compiler bug
-                FLOAT_TYPE value = scale * FLOAT_TYPE(A_TO_FLOAT(data_a[a_offset + min(col, ncols - 1)]));
-                if (do_multiply) {
-                    value *= FLOAT_TYPE(B_TO_FLOAT(data_b[b_offset + fastmod(col, p.ne10)]));
-                }
-                data_d[d_offset + col] = D_TYPE(value);
-            }
-#else
-            if (do_multiply) {
-                if (ncols > p.ne10) {
-                    [[unroll]] for (uint col = tid, idx = 0; idx < num_iters; col += BLOCK_SIZE, ++idx) {
-                        if (col >= ncols) {
-                            continue;
-                        }
-                        FLOAT_TYPE value = scale * FLOAT_TYPE(A_TO_FLOAT(data_a[a_offset + col])) * FLOAT_TYPE(B_TO_FLOAT(data_b[b_offset + fastmod(col, p.ne10)]));
-#if RMS_NORM_ADD_FUSION
-                        value += FLOAT_TYPE(C_TO_FLOAT(data_c[d_offset + col]));
-                        if (do_post_multiply) {
-                            value *= FLOAT_TYPE(data_e[0]);
-                        }
-#endif
-                        data_d[d_offset + col] = FLOAT_TO_D(value);
-                    }
-                } else {
-                    [[unroll]] for (uint col = tid, idx = 0; idx < num_iters; col += BLOCK_SIZE, ++idx) {
-                        if (col >= ncols) {
-                            continue;
-                        }
-                        FLOAT_TYPE value = scale * FLOAT_TYPE(A_TO_FLOAT(data_a[a_offset + col])) * FLOAT_TYPE(B_TO_FLOAT(data_b[b_offset + col]));
-#if RMS_NORM_ADD_FUSION
-                        value += FLOAT_TYPE(C_TO_FLOAT(data_c[d_offset + col]));
-                        if (do_post_multiply) {
-                            value *= FLOAT_TYPE(data_e[0]);
-                        }
-#endif
-                        data_d[d_offset + col] = FLOAT_TO_D(value);
-                    }
-                }
-            } else {
-                [[unroll]] for (uint col = tid, idx = 0; idx < num_iters; col += BLOCK_SIZE, ++idx) {
-                    if (col >= ncols) {
-                        continue;
-                    }
-                    store_result(d_offset - get_doffset() + col, scale * FLOAT_TYPE(A_TO_FLOAT(data_a[a_offset + col])));
+            [[unroll]] for (uint col = tid, idx = 0; idx < num_iters; col += BLOCK_SIZE, ++idx) {
+                if (col >= ncols) {
+                    continue;
                 }
+                store_result(d_offset + col, scale * FLOAT_TYPE(A_TO_FLOAT(data_a[a_offset + col])));
             }
 #ifdef EPILOGUE_ROW_PHASE
             // The epilogue's row step (e.g. rope) reads the row that the first phase wrote to shared memory.
             barrier();
             [[unroll]] for (uint col = tid, idx = 0; idx < num_iters; col += BLOCK_SIZE, ++idx) {
                 if (col < ncols) {
-                    epilogue_row_phase(d_offset - get_doffset() + col);
-                }
-            }
-#endif
-#endif
-#if RMS_NORM_ROPE_FUSION
-            barrier();
-            rope_params rp = p.rope;
-            for (uint t = 2*tid; t < ncols; t += 2*BLOCK_SIZE) {
-                if (rp.rope_mode == GGML_ROPE_TYPE_NEOX) {
-                    rope_neox(t, row, channel, samp, rp);
-                } else if (rp.rope_mode == GGML_ROPE_TYPE_NORMAL) {
-                    rope_norm(t, row, channel, samp, rp);
-                } else if (rp.rope_mode == GGML_ROPE_TYPE_MROPE || rp.rope_mode == GGML_ROPE_TYPE_IMROPE) {
-                    rope_multi(t, row, channel, samp, rp);
+                    epilogue_row_phase(d_offset + col);
                 }
             }
 #endif
@@ -221,10 +104,7 @@ void rms_norm(uint num_iters) {
 }
 
 void main() {
-#if RMS_NORM_ROPE_FUSION
-    const uint num_blocks = (p.ne00 + BLOCK_SIZE - 1) / BLOCK_SIZE;
-    rms_norm(num_blocks);
-#elif defined(EPILOGUE_ROW_SIZE)
+#ifdef EPILOGUE_ROW_SIZE
     // A generated epilogue is compiled for one row size, so only that loop count is needed.
     rms_norm((EPILOGUE_ROW_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE);
 #else
diff --git src/ggml-vulkan/vulkan-shaders/rms_norm_head.glsl src/ggml-vulkan/vulkan-shaders/rms_norm_head.glsl
new file mode 100644
index 00000000..8b325b64
--- /dev/null
+++ src/ggml-vulkan/vulkan-shaders/rms_norm_head.glsl
@@ -0,0 +1,23 @@
+#extension GL_EXT_shader_16bit_storage : require
+#extension GL_EXT_control_flow_attributes : require
+
+#include "types.glsl"
+
+layout (push_constant) uniform parameter
+{
+    uint ne00; uint ne02; uint ne03;
+    uint nb01; uint nb02; uint nb03;
+    uint a_offset; uint d_offset;
+    float eps;
+    uint num_partials;
+#ifdef EPILOGUE
+    // element offsets into the tensors a generated epilogue reads and writes (see store_hook.glsl)
+    uint epilogue_offs[EPILOGUE_NUM_SLOTS];
+#endif
+} p;
+
+layout (binding = 0) readonly buffer A {A_TYPE data_a[];};
+layout (binding = 1) writeonly buffer D {D_TYPE data_d[];};
+
+#define STORE_DEFAULT(idx, v) data_d[p.d_offset + (idx)] = FLOAT_TO_D(v)
+#include "store_hook.glsl"
diff --git src/ggml-vulkan/vulkan-shaders/rms_norm_partials.comp src/ggml-vulkan/vulkan-shaders/rms_norm_partials.comp
index 93c3bfa5..724facb8 100644
--- src/ggml-vulkan/vulkan-shaders/rms_norm_partials.comp
+++ src/ggml-vulkan/vulkan-shaders/rms_norm_partials.comp
@@ -1,30 +1,15 @@
 #version 450
 
-#include "generic_binary_head.glsl"
-#include "types.glsl"
+#include "rms_norm_head.glsl"
 
-#define STORE_DEFAULT(idx, v) data_d[get_doffset() + (idx)] = D_TYPE(v)
-#include "store_hook.glsl"
-
-#extension GL_EXT_control_flow_attributes : enable
 #extension GL_KHR_shader_subgroup_arithmetic : enable
 #extension GL_KHR_shader_subgroup_basic : enable
 
 #define BLOCK_SIZE 128
 
-layout (constant_id = 1) const bool do_multiply = false;
-#if RMS_NORM_ADD_FUSION
-layout (constant_id = 2) const bool do_post_multiply = false;
-#endif
-
 layout(local_size_x = BLOCK_SIZE, local_size_y = 1, local_size_z = 1) in;
 
-layout (binding = 3, std430) readonly buffer PartialsBuf {float partial_sums[];};
-
-#if RMS_NORM_ADD_FUSION
-layout (binding = 4) readonly buffer C {float data_c[];};
-layout (binding = 5) readonly buffer E {float data_e[];};
-#endif
+layout (binding = 2, std430) readonly buffer PartialsBuf {float partial_sums[];};
 
 shared FLOAT_TYPE sumsh[BLOCK_SIZE];
 
@@ -44,13 +29,12 @@ void main() {
     const uint stride_channel   = p.nb02;
     const uint stride_sample    = p.nb03;
 
-    uint32_t a_offset = samp*stride_sample + channel*stride_channel + row*stride_row + get_aoffset();
-    uint32_t b_offset = src1_idx(0, row, channel, samp) + get_boffset();
-    uint32_t d_offset = ((samp*nchannels + channel)*nrows + row)*ncols + get_doffset();
+    const uint a_offset = samp*stride_sample + channel*stride_channel + row*stride_row + p.a_offset;
+    const uint d_offset = ((samp*nchannels + channel)*nrows + row)*ncols;
 
     FLOAT_TYPE sum = FLOAT_TYPE(0.0f); // partial sum for thread in warp
 
-    uint32_t num_partials = p.param3;
+    uint32_t num_partials = p.num_partials;
     for (uint32_t i = gl_SubgroupInvocationID; i < num_partials; i += gl_SubgroupSize) {
         sum += partial_sums[i];
     }
@@ -62,29 +46,7 @@ void main() {
     }
 
     const FLOAT_TYPE mean = sum / FLOAT_TYPE(ncols);
-    const FLOAT_TYPE scale = inversesqrt(mean + FLOAT_TYPE(p.param1));
+    const FLOAT_TYPE scale = inversesqrt(mean + FLOAT_TYPE(p.eps));
 
-    if (do_multiply) {
-        if (ncols > p.ne10) {
-            FLOAT_TYPE value = scale * FLOAT_TYPE(data_a[a_offset + col]) * FLOAT_TYPE(data_b[b_offset + fastmod(col, p.ne10)]);
-#if RMS_NORM_ADD_FUSION
-            value += FLOAT_TYPE(data_c[d_offset + col]);
-            if (do_post_multiply) {
-                value *= FLOAT_TYPE(data_e[0]);
-            }
-#endif
-            data_d[d_offset + col] = D_TYPE(value);
-        } else {
-            FLOAT_TYPE value = scale * FLOAT_TYPE(data_a[a_offset + col]) * FLOAT_TYPE(data_b[b_offset + col]);
-#if RMS_NORM_ADD_FUSION
-            value += FLOAT_TYPE(data_c[d_offset + col]);
-            if (do_post_multiply) {
-                value *= FLOAT_TYPE(data_e[0]);
-            }
-#endif
-            data_d[d_offset + col] = D_TYPE(value);
-        }
-    } else {
-        store_result(d_offset - get_doffset() + col, scale * FLOAT_TYPE(data_a[a_offset + col]));
-    }
+    store_result(d_offset + col, scale * FLOAT_TYPE(data_a[a_offset + col]));
 }
diff --git src/ggml-vulkan/vulkan-shaders/rope_funcs.glsl src/ggml-vulkan/vulkan-shaders/rope_funcs.glsl
index b6b01318..f46cd890 100644
--- src/ggml-vulkan/vulkan-shaders/rope_funcs.glsl
+++ src/ggml-vulkan/vulkan-shaders/rope_funcs.glsl
@@ -27,12 +27,7 @@ void rope_store(const uint idst, const float value, const rope_params p) {
 #include "rope_yarn.glsl"
 
 uint rope_a_coord(const uint i0, const uint i01, const uint i02, const uint i03, rope_params p) {
-#if RMS_NORM_ROPE_FUSION
-    // Per-row offset in shared memory
-    const uint ix = i0;
-#else
     const uint ix = p.a_offset + i03*p.nb03 + i02*p.nb02 + i01*p.nb01 + i0;
-#endif
     return ix;
 }
 
diff --git src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp
index 5a8c71ef..0a649afd 100644
--- src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp
+++ src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp
@@ -684,24 +684,11 @@ void process_shaders() {
     string_to_spv("group_norm_f32", "group_norm.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
     for (bool use_subgroups : {false, true}) {
         const std::string suffix = use_subgroups ? "_subgroup" : "";
-        const auto rms_dict = merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"C_TYPE", "float"}, {"D_TYPE", "float"}, {"USE_SUBGROUP_ADD", use_subgroups ? "1" : "0"}});
-        const auto rms_bf16_dict = merge_maps(base_dict, {{"A_TYPE", "uint16_t"}, {"B_TYPE", "float"}, {"C_TYPE", "float"}, {"D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}, {"USE_SUBGROUP_ADD", use_subgroups ? "1" : "0"}});
-        string_to_spv("rms_norm_f32" + suffix, "rms_norm.comp", rms_dict);
-        string_to_spv("rms_norm_bf16" + suffix, "rms_norm.comp", rms_bf16_dict);
-        string_to_spv("rms_norm_mul_add_f32" + suffix, "rms_norm.comp", merge_maps(rms_dict, {{"RMS_NORM_ADD_FUSION", "1"}}));
-        string_to_spv("rms_norm_mul_add_bf16_f32" + suffix, "rms_norm.comp", merge_maps(rms_bf16_dict, {{"RMS_NORM_ADD_FUSION", "1"}}));
-        string_to_spv("rms_norm_mul_add_bf16_bf16" + suffix, "rms_norm.comp", merge_maps({{"C_TYPE", "uint16_t"}, {"DATA_C_BF16", "1"}, {"RMS_NORM_ADD_FUSION", "1"}}, rms_bf16_dict));
-        string_to_spv("rms_norm_set_rows_f32_f32" + suffix, "rms_norm.comp", merge_maps(rms_dict, {{"RMS_NORM_SET_ROWS_FUSION", "1"}}));
-        string_to_spv("rms_norm_set_rows_f32_f16" + suffix, "rms_norm.comp", merge_maps({{"D_TYPE", "float16_t"}, {"RMS_NORM_SET_ROWS_FUSION", "1"}}, rms_dict)); // keep rms_dict last so 'merge_maps' overwrites the value for key 'D_TYPE'
-        string_to_spv("rms_norm_mul_rope_f32_f32" + suffix, "rms_norm.comp", merge_maps(rms_dict, {{"ROPE_D_TYPE", "float"}, {"RMS_NORM_ROPE_FUSION", "1"}}));
-        string_to_spv("rms_norm_mul_rope_f32_f16" + suffix, "rms_norm.comp", merge_maps(rms_dict, {{"ROPE_D_TYPE", "float16_t"}, {"RMS_NORM_ROPE_FUSION", "1"}}));
-        // bf16 activations with an f32 weight: data_d is shared FLOAT_TYPE, the rope output is bf16 or an f16 KV row
-        const auto rms_bf16_rope_dict = merge_maps(base_dict, {{"A_TYPE", "uint16_t"}, {"B_TYPE", "float"}, {"C_TYPE", "float"}, {"D_TYPE", "float"}, {"DATA_A_BF16", "1"}, {"USE_SUBGROUP_ADD", use_subgroups ? "1" : "0"}});
-        string_to_spv("rms_norm_mul_rope_bf16_bf16" + suffix, "rms_norm.comp", merge_maps(rms_bf16_rope_dict, {{"ROPE_D_TYPE", "uint16_t"}, {"DATA_D_BF16", "1"}, {"RMS_NORM_ROPE_FUSION", "1"}}));
-        string_to_spv("rms_norm_mul_rope_bf16_f16" + suffix, "rms_norm.comp", merge_maps(rms_bf16_rope_dict, {{"ROPE_D_TYPE", "float16_t"}, {"RMS_NORM_ROPE_FUSION", "1"}}));
+        const std::map<std::string, std::string> rms_dict = {{"USE_SUBGROUP_ADD", use_subgroups ? "1" : "0"}};
+        string_to_spv("rms_norm_f32" + suffix, "rms_norm.comp", merge_maps(merge_maps(base_dict, rms_dict), {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
+        string_to_spv("rms_norm_bf16" + suffix, "rms_norm.comp", merge_maps(merge_maps(base_dict, rms_dict), {{"A_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}}));
     }
-    string_to_spv("rms_norm_mul_add_partials_f32", "rms_norm_partials.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"RMS_NORM_ADD_FUSION", "1"}}));
-    string_to_spv("rms_norm_partials_f32", "rms_norm_partials.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
+    string_to_spv("rms_norm_partials_f32", "rms_norm_partials.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
     string_to_spv("rms_norm_back_f32", "rms_norm_back.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
     string_to_spv("l2_norm_f32", "l2_norm.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
 
@@ -990,6 +977,11 @@ void process_shaders() {
     string_to_spv("count_experts_bf16", "count_experts.comp", merge_maps(base_dict, {{"DST_TYPE", "uint16_t"}}));
     string_to_spv("count_experts_subgroup_bf16", "count_experts.comp", merge_maps(base_dict, {{"DST_TYPE", "uint16_t"}, {"USE_SUBGROUPS", "1"}}));
 
+    string_to_spv("cache_assign",   "cache_assign.comp", {});
+    string_to_spv("cache_book",     "cache_book.comp",   {});
+    string_to_spv("cache_fill_v4",  "cache_fill.comp",   {{"UNIT", "uvec4"}, {"UNIT_SIZE", "16"}});
+    string_to_spv("cache_fill_u32", "cache_fill.comp",   {{"UNIT", "uint"},  {"UNIT_SIZE", "4"}});
+
     for (std::string dim_str : {"", "_3d"}) {
         for (bool bda : {false, true}) {
             std::string bda_str = bda ? "_bda" : "";
diff --git src/ggml-webgpu/wgsl-shaders/flash_attn.wgsl src/ggml-webgpu/wgsl-shaders/flash_attn.wgsl
index 1ce34cbd..fd98e14c 100644
--- src/ggml-webgpu/wgsl-shaders/flash_attn.wgsl
+++ src/ggml-webgpu/wgsl-shaders/flash_attn.wgsl
@@ -56,7 +56,7 @@ var<workgroup> exp_sum_shmem: array<f32, Q_TILE>;
 
 fn calc_softmax_term(kv_idx: u32, q_tile_row: u32, slope: f32) -> f32 {
     var v = select(FLOAT_MIN,
-                   f32(inter_shmem[kv_idx + q_tile_row * KV_TILE]) * params.scale,
+                   f32(inter_shmem[kv_idx + q_tile_row * KV_TILE]),
                    kv_idx < KV_TILE);
 #ifdef LOGIT_SOFTCAP
     v = params.logit_softcap * tanh(v);
@@ -130,7 +130,7 @@ fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
     let head = f32(head_idx);
     let slope = select(1.0, select(pow(params.m1, 2.0 * (head - params.n_head_log2) + 1.0), pow(params.m0, head + 1.0), head < params.n_head_log2), params.max_bias > 0);
 
-    // load q tile into shared memory
+    // Scale Q on load to reduce the risk of overflow in the f16 dot product.
     for (var elem_idx = local_id.x; elem_idx < Q_TILE * HEAD_DIM_QK; elem_idx += WG_SIZE) {
         let q_row = elem_idx / HEAD_DIM_QK;
         let q_col = elem_idx % HEAD_DIM_QK;
@@ -138,7 +138,7 @@ fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
         let global_q_row_offset = q_head_offset + head_q_row * params.stride_q1;
         q_shmem[elem_idx] = f16(select(
             0.0,
-            Q[global_q_row_offset + q_col],
+            Q[global_q_row_offset + q_col] * params.scale,
             head_q_row < params.seq_len_q && q_col < HEAD_DIM_QK));
     }
 
