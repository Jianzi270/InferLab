// Standalone NVRTC kernels. No headers, host compiler, or build step required.
// Sizes passed by gpu_probe.py are powers of two, aligned to 256 threads.
extern "C" {

__global__ void seed(uint4 *dst, unsigned seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 v;
    unsigned x = i ^ seed;
    auto next = [&]() {
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        // Finite for FP32, FP16 and BF16 GEMMs.
        return 0x3c003c00u | (x & 0x003f003fu);
    };
    v.x = next(); v.y = next(); v.z = next(); v.w = next();
    dst[i] = v;
}

__global__ void read_vram(const uint4 *src, unsigned *sink) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 v = src[i];
    unsigned x = v.x ^ v.y ^ v.z ^ v.w;
    // Keep the loads live, with only one 4-byte result per 512 bytes read.
    for (int d = 16; d > 0; d >>= 1)
        x ^= __shfl_down_sync(0xffffffff, x, d);
    if (!(i & 31)) sink[i >> 5] = x;
}

__global__ void write_vram(uint4 *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = i * 0x9e3779b9u;
    dst[i] = make_uint4(x, x * 31u, x * 37u, x * 41u);
}

__global__ void copy_vram(const uint4 *src, uint4 *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}

__global__ void triad(const float4 *a, const float4 *b, float4 *dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 x = a[i], y = b[i];
    dst[i] = make_float4(x.x + 1.3f * y.x, x.y + 1.3f * y.y,
                         x.z + 1.3f * y.z, x.w + 1.3f * y.w);
}

} // extern "C"

// Each operation is a permutation modulo 2^k. Link every 32-byte sector
// into one shuffled cycle, without uploading a host-side pointer chain.
__device__ unsigned permute(unsigned x, unsigned mask) {
    x &= mask;
    x = ((x ^ (x >> 7)) * 0x9e3779b9u) & mask;
    x = ((x ^ (x >> 11)) * 0x85ebca6bu) & mask;
    return x ^ (x >> 5);
}

extern "C" __global__ void link_chain(unsigned *next, unsigned mask) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    next[permute(i, mask) * 8] = permute(i + 1, mask) * 8;
}

extern "C" __global__ void chase(const unsigned *next, unsigned *cursor, int steps) {
    unsigned x = *cursor;
    for (int i = 0; i < steps; i++)
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(x) : "l"(next + x));
    *cursor = x;
}

extern "C" __global__ void chase_shared(unsigned *sink, int steps) {
    __shared__ volatile unsigned next[1024];
    for (unsigned i = threadIdx.x; i < 1024; i += blockDim.x)
        next[permute(i, 1023)] = permute(i + 1, 1023);
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned x = 0;
        for (int i = 0; i < steps; i++) x = next[x];
        *sink = x;
    }
}

extern "C" __global__ void read_cache_bw(const uint4 *src, unsigned *sink, unsigned mask, int passes) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned stride = gridDim.x * blockDim.x;
    unsigned step = stride + 33u;
    unsigned acc = 0;
    for (int p = 0; p < passes; p++) {
        // step = stride + 33 advances across the full buffer for large VRAM arrays (>1 MiB)
        // while reducing modulo small masks to 33, avoiding power-of-two L1 set aliasing.
        unsigned idx = (tid + (unsigned)p * step) & mask;
        const uint4 v = src[idx];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    for (int d = 16; d > 0; d >>= 1)
        acc ^= __shfl_down_sync(0xffffffff, acc, d);
    if (!(tid & 31)) sink[tid >> 5] = acc;
}
