/*
 * InferLab native hardware probe & microbenchmark (core/inferlab_probe.cpp)
 *
 * Self-contained C++17 microbenchmark for Phase 2 Profiler:
 *   --info       CPUID SIMD flags (OS XSAVE verified), exact cache hierarchy,
 *                hybrid core topology (P-core / E-core on Windows; Linux
 *                reports sysfs package/core/cache topology), base frequency.
 *   --bandwidth  Multi-threaded STREAM-style Read / Copy / Triad DRAM bandwidth
 *                (decimal GB/s = 1e9 bytes/s to match DDR transfer specs).
 *   --cache      Working-set sweep (8 KiB .. 128 MiB) measuring sequential read
 *                bandwidth (GB/s) and Sattolo pointer-chasing latency (ns).
 *   --compute    Empirical peak FP32 FMA throughput (GFLOP/s) across threads.
 *   --all        Run info + bandwidth + cache + compute in one JSON payload.
 *
 * Runtime CPUID dispatch is used so the compiled binary never executes AVX2/FMA
 * instructions on a CPU that lacks OS-enabled support.
 */

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <intrin.h>
#include <malloc.h>
#include <windows.h>
#else
#include <cpuid.h>
#include <stdlib.h>
#if defined(__linux__)
#include <cctype>
#include <dirent.h>
#include <set>
#include <unistd.h>
#include <utility>
#endif
#endif

namespace {

using Clock = std::chrono::steady_clock;

void* aligned_alloc_64(size_t bytes) {
    size_t padded = (bytes + 63) & ~size_t(63);
    if (padded == 0) padded = 64;
#ifdef _WIN32
    return _aligned_malloc(padded, 64);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, padded) != 0) return nullptr;
    return ptr;
#endif
}

void aligned_free_64(void* ptr) {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double vec_median(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// CPUID & SIMD capability detection (with OS XSAVE / XGETBV verification)
// ---------------------------------------------------------------------------

void cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t regs[4]) {
#ifdef _WIN32
    int r[4] = {0, 0, 0, 0};
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i = 0; i < 4; ++i) regs[i] = static_cast<uint32_t>(r[i]);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

uint64_t xgetbv_0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

struct SimdInfo {
    std::string vendor;
    std::string brand;
    bool sse4_2 = false;
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool avx_vnni = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512_vnni = false;
    bool amx = false;
    int simd_width_bits = 128;
    int base_mhz = 0;
    int max_mhz = 0;
};

SimdInfo detect_simd() {
    SimdInfo info;
    uint32_t r[4] = {0};
    cpuid_query(0, 0, r);
    uint32_t max_leaf = r[0];
    char vendor[13] = {0};
    std::memcpy(vendor + 0, &r[1], 4);
    std::memcpy(vendor + 4, &r[3], 4);
    std::memcpy(vendor + 8, &r[2], 4);
    info.vendor = vendor;

    cpuid_query(0x80000000u, 0, r);
    if (r[0] >= 0x80000004u) {
        char brand[49] = {0};
        for (uint32_t i = 0; i < 3; ++i) {
            cpuid_query(0x80000002u + i, 0, r);
            std::memcpy(brand + i * 16, r, 16);
        }
        std::string b(brand);
        size_t start = b.find_first_not_of(' ');
        size_t end = b.find_last_not_of(' ');
        info.brand = (start == std::string::npos) ? "" : b.substr(start, end - start + 1);
    }

    if (max_leaf >= 1) {
        cpuid_query(1, 0, r);
        uint32_t ecx = r[2];
        info.sse4_2 = (ecx & (1u << 20)) != 0;
        bool osxsave = (ecx & (1u << 27)) != 0;
        bool cpu_avx = (ecx & (1u << 28)) != 0;
        bool cpu_fma = (ecx & (1u << 12)) != 0;
        bool cpu_f16c = (ecx & (1u << 29)) != 0;

        bool os_avx = false;
        bool os_avx512 = false;
        bool os_tile = false;
        if (osxsave) {
            uint64_t xcr0 = xgetbv_0();
            os_avx = ((xcr0 & 0x6ULL) == 0x6ULL);          // XMM + YMM
            os_avx512 = ((xcr0 & 0xE6ULL) == 0xE6ULL);     // + OPMASK + ZMM
            os_tile = ((xcr0 & 0x60000ULL) == 0x60000ULL); // TILECFG + TILEDATA
        }

        info.avx = cpu_avx && os_avx;
        info.fma = cpu_fma && info.avx;
        info.f16c = cpu_f16c && info.avx;

        if (max_leaf >= 7) {
            uint32_t r7_0[4] = {0};
            cpuid_query(7, 0, r7_0);
            uint32_t max_subleaf = r7_0[0];
            uint32_t ebx = r7_0[1];
            uint32_t ecx7 = r7_0[2];
            uint32_t edx7 = r7_0[3];

            info.avx2 = info.avx && ((ebx & (1u << 5)) != 0);
            info.avx512f = info.avx && os_avx512 && ((ebx & (1u << 16)) != 0);
            info.avx512bw = info.avx512f && ((ebx & (1u << 30)) != 0);
            info.avx512vl = info.avx512f && ((ebx & (1u << 31)) != 0);
            info.avx512_vnni = info.avx512f && ((ecx7 & (1u << 11)) != 0);
            info.amx = os_tile && ((edx7 & (1u << 24)) != 0);

            if (max_subleaf >= 1) {
                uint32_t r7_1[4] = {0};
                cpuid_query(7, 1, r7_1);
                info.avx_vnni = info.avx && ((r7_1[0] & (1u << 4)) != 0);
            }
        }
    }

    if (max_leaf >= 0x16) {
        cpuid_query(0x16, 0, r);
        info.base_mhz = static_cast<int>(r[0] & 0xFFFFu);
        info.max_mhz = static_cast<int>(r[1] & 0xFFFFu);
    }
    // Windows' ~MHz registry value is not the processor's nominal base clock.

    if (info.avx512f) info.simd_width_bits = 512;
    else if (info.avx2 || info.avx) info.simd_width_bits = 256;
    else info.simd_width_bits = 128;

    return info;
}

// ---------------------------------------------------------------------------
// Cache Hierarchy & Hybrid Core Topology (Windows WinAPI / Linux sysfs)
// ---------------------------------------------------------------------------

struct CacheGroup {
    int level = 0;
    std::string type;  // "data", "instruction", "unified"
    uint64_t size_bytes = 0;
    int line_size = 0;
    int associativity = 0;
    int instances = 0;
};

struct CoreClassInfo {
    int efficiency_class = 0;
    int physical_cores = 0;
    int logical_threads = 0;
    bool smt = false;
};

struct TopologyInfo {
    std::vector<CacheGroup> caches;
    std::vector<CoreClassInfo> core_classes;
    int physical_cores = 0;
    int logical_threads = 0;
    bool hybrid = false;
#ifdef _WIN32
    DWORD_PTR cache_cpu_mask = 0;
#endif
};

#if defined(__linux__)
// ---------------------------------------------------------------------------
// Linux topology discovery via /sys/devices/system/cpu
// ---------------------------------------------------------------------------

// Read a small sysfs attribute as trimmed text. Returns false when the file
// cannot be opened; an empty file yields true with an empty string.
bool read_sysfs_text(const std::string& path, std::string& out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    out.clear();
    char buf[256];
    size_t n = 0;
    while (out.size() < 4096 && (n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
        out.append(buf, n);
    }
    std::fclose(fp);
    size_t begin = out.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        out.clear();
        return true;
    }
    size_t end = out.find_last_not_of(" \t\r\n");
    out = out.substr(begin, end - begin + 1);
    return true;
}

bool parse_sysfs_int(const std::string& text, int& out) {
    if (text.empty()) return false;
    int value = 0;
    auto res = std::from_chars(text.data(), text.data() + text.size(), value);
    if (res.ec != std::errc{} || res.ptr != text.data() + text.size()) return false;
    out = value;
    return true;
}

// sysfs cache size attributes use suffixes such as "48K", "1280K", "18M", "2G".
bool parse_cache_size_bytes(const std::string& text, uint64_t& out) {
    if (text.empty()) return false;
    char* end = nullptr;
    double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || !(value > 0.0) || value > 1e15) return false;
    while (*end == ' ' || *end == '\t') ++end;
    uint64_t multiplier = 1;
    switch (*end) {
        case 'K': case 'k': multiplier = 1024ULL; break;
        case 'M': case 'm': multiplier = 1024ULL * 1024ULL; break;
        case 'G': case 'g': multiplier = 1024ULL * 1024ULL * 1024ULL; break;
        case '\0': break;
        default: return false;
    }
    double bytes = value * static_cast<double>(multiplier);
    if (!(bytes >= 1.0) || bytes > 1e15) return false;
    out = static_cast<uint64_t>(bytes + 0.5);
    return true;
}

// sysfs reports Data / Instruction / Unified; normalize to the same lowercase
// vocabulary ("data", "instruction", "unified") as the Windows branch.
std::string map_cache_type(const std::string& raw) {
    std::string lower;
    lower.reserve(raw.size());
    for (char ch : raw) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower.empty()) return "unified";
    return lower;
}

// Enumerate online CPUs by scanning cpu[0-9]+ under /sys/devices/system/cpu.
// CPUs without an `online` attribute (typically CPU 0) are treated as online.
std::vector<int> enumerate_linux_online_cpus() {
    std::vector<int> cpus;
    DIR* dir = opendir("/sys/devices/system/cpu");
    if (!dir) return cpus;
    const std::string root = "/sys/devices/system/cpu/";
    while (struct dirent* ent = readdir(dir)) {
        const char* name = ent->d_name;
        if (std::strncmp(name, "cpu", 3) != 0) continue;
        const char* digits = name + 3;
        if (*digits < '0' || *digits > '9') continue;
        char* end = nullptr;
        long id = std::strtol(digits, &end, 10);
        if (end == digits || *end != '\0' || id < 0 || id > 1000000) continue;
        std::string online;
        if (read_sysfs_text(root + name + "/online", online) && !online.empty() && online != "1") {
            continue;  // explicitly offline
        }
        cpus.push_back(static_cast<int>(id));
    }
    closedir(dir);
    std::sort(cpus.begin(), cpus.end());
    return cpus;
}

TopologyInfo detect_topology_linux() {
    TopologyInfo topo;
    const std::string root = "/sys/devices/system/cpu/";
    std::vector<int> cpus = enumerate_linux_online_cpus();

    if (cpus.empty()) {
        // sysfs is unavailable (e.g. restricted container): fall back to sysconf.
        long online = sysconf(_SC_NPROCESSORS_ONLN);
        if (online > 0) topo.logical_threads = static_cast<int>(online);
        // Without sysfs topology we cannot see SMT siblings; assume 1 thread/core.
        topo.physical_cores = topo.logical_threads;
        return topo;
    }
    topo.logical_threads = static_cast<int>(cpus.size());

    struct CacheKey {
        int level;
        std::string type;
        uint64_t size_bytes;
        int line_size;
        int associativity;
        bool operator<(const CacheKey& o) const {
            if (level != o.level) return level < o.level;
            if (type != o.type) return type < o.type;
            if (size_bytes != o.size_bytes) return size_bytes > o.size_bytes;
            if (line_size != o.line_size) return line_size < o.line_size;
            return associativity < o.associativity;
        }
    };
    struct CacheAccum {
        CacheGroup group;
        std::set<std::string> shared_lists;
    };
    std::map<CacheKey, CacheAccum> grouped;
    std::set<std::pair<int, int>> cores;  // unique (physical_package_id, core_id)
    int unknown_topology_cpus = 0;

    for (int cpu : cpus) {
        const std::string base = root + "cpu" + std::to_string(cpu);
        std::string text;
        int package_id = -1;
        if (read_sysfs_text(base + "/topology/physical_package_id", text)) {
            parse_sysfs_int(text, package_id);
        }
        int core_id = 0;
        if (read_sysfs_text(base + "/topology/core_id", text) && parse_sysfs_int(text, core_id)) {
            cores.insert(std::make_pair(package_id, core_id));
        } else {
            // No topology attributes: count this logical CPU as its own core.
            ++unknown_topology_cpus;
        }

        const std::string cache_dir = base + "/cache";
        DIR* cdir = opendir(cache_dir.c_str());
        if (!cdir) continue;
        while (struct dirent* ent = readdir(cdir)) {
            const char* name = ent->d_name;
            if (std::strncmp(name, "index", 5) != 0) continue;
            const char* digits = name + 5;
            if (*digits < '0' || *digits > '9') continue;
            const std::string idx = cache_dir + "/" + name;
            int level = 0;
            if (!read_sysfs_text(idx + "/level", text) || !parse_sysfs_int(text, level) || level <= 0) continue;
            std::string raw_type;
            if (!read_sysfs_text(idx + "/type", raw_type) || raw_type.empty()) continue;
            uint64_t size_bytes = 0;
            if (!read_sysfs_text(idx + "/size", text) || !parse_cache_size_bytes(text, size_bytes)) continue;
            int line_size = 0;
            if (!(read_sysfs_text(idx + "/coherency_line_size", text) &&
                  parse_sysfs_int(text, line_size) && line_size > 0)) {
                line_size = 0;
            }
            int associativity = -1;
            if (!(read_sysfs_text(idx + "/ways_of_associativity", text) &&
                  parse_sysfs_int(text, associativity) && associativity > 0)) {
                associativity = -1;  // unknown, same convention as Windows' 0xFF sentinel
            }
            std::string shared;
            if (!read_sysfs_text(idx + "/shared_cpu_list", shared) || shared.empty()) {
                shared = "cpu" + std::to_string(cpu);
            }
            CacheKey key{level, map_cache_type(raw_type), size_bytes, line_size, associativity};
            auto& acc = grouped[key];
            acc.group.level = key.level;
            acc.group.type = key.type;
            acc.group.size_bytes = key.size_bytes;
            acc.group.line_size = key.line_size;
            acc.group.associativity = key.associativity;
            acc.shared_lists.insert(shared);
        }
        closedir(cdir);
    }

    topo.physical_cores = static_cast<int>(cores.size()) + unknown_topology_cpus;
    topo.caches.reserve(grouped.size());
    for (const auto& kv : grouped) {
        CacheGroup group = kv.second.group;
        // Every CPU sharing a cache reports the same shared_cpu_list, so the
        // unique list count is the number of physical cache instances.
        group.instances = static_cast<int>(kv.second.shared_lists.size());
        topo.caches.push_back(std::move(group));
    }
    // hybrid stays false and core_classes stays empty: Linux sysfs exposes no
    // portable P-core / E-core classification, so none is fabricated here.
    return topo;
}
#endif  // __linux__

TopologyInfo detect_topology() {
    TopologyInfo topo;
#ifdef _WIN32
    // 1. Processor cores & efficiency classes (P-core vs E-core)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            std::map<int, CoreClassInfo> by_class;
            GROUP_AFFINITY affinity{};
            GetThreadGroupAffinity(GetCurrentThread(), &affinity);
            int best_class = -1;
            size_t offset = 0;
            while (offset < len) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
                if (info->Relationship == RelationProcessorCore) {
                    int eclass = static_cast<int>(info->Processor.EfficiencyClass);
                    int threads_in_core = 0;
                    for (WORD g = 0; g < info->Processor.GroupCount; ++g) {
                        KAFFINITY mask = info->Processor.GroupMask[g].Mask;
                        if (info->Processor.GroupMask[g].Group == affinity.Group && eclass > best_class) {
                            KAFFINITY allowed = mask & affinity.Mask;
                            if (allowed) {
                                topo.cache_cpu_mask = allowed & (~allowed + 1);
                                best_class = eclass;
                            }
                        }
                        while (mask) {
                            threads_in_core += static_cast<int>(mask & 1);
                            mask >>= 1;
                        }
                    }
                    auto& cls = by_class[eclass];
                    cls.efficiency_class = eclass;
                    cls.physical_cores += 1;
                    cls.logical_threads += threads_in_core;
                    if (threads_in_core > 1) cls.smt = true;
                    topo.physical_cores += 1;
                    topo.logical_threads += threads_in_core;
                }
                offset += info->Size;
            }
            for (auto& kv : by_class) {
                topo.core_classes.push_back(kv.second);
            }
            // Sort highest efficiency_class first (P-cores before E-cores)
            std::sort(topo.core_classes.begin(), topo.core_classes.end(),
                      [](const CoreClassInfo& a, const CoreClassInfo& b) {
                          return a.efficiency_class > b.efficiency_class;
                      });
            topo.hybrid = (topo.core_classes.size() > 1);
        }
    }

    // 2. Cache hierarchy (exact per-instance descriptors from OS)
    len = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationCache,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            struct Key {
                int level;
                std::string type;
                uint64_t size;
                bool operator<(const Key& o) const {
                    if (level != o.level) return level < o.level;
                    if (type != o.type) return type < o.type;
                    return size > o.size;
                }
            };
            std::map<Key, CacheGroup> grouped;
            size_t offset = 0;
            while (offset < len) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
                if (info->Relationship == RelationCache) {
                    const CACHE_RELATIONSHIP& c = info->Cache;
                    std::string ctype = "unified";
                    if (c.Type == CacheData) ctype = "data";
                    else if (c.Type == CacheInstruction) ctype = "instruction";
                    else if (c.Type == CacheTrace) ctype = "trace";
                    Key k{static_cast<int>(c.Level), ctype, static_cast<uint64_t>(c.CacheSize)};
                    auto& grp = grouped[k];
                    grp.level = k.level;
                    grp.type = k.type;
                    grp.size_bytes = k.size;
                    grp.line_size = static_cast<int>(c.LineSize);
                    grp.associativity = (c.Associativity == 0xFF) ? -1 : static_cast<int>(c.Associativity);
                    grp.instances += 1;
                }
                offset += info->Size;
            }
            for (auto& kv : grouped) {
                topo.caches.push_back(kv.second);
            }
        }
    }
#elif defined(__linux__)
    topo = detect_topology_linux();
#endif
    return topo;
}

// ---------------------------------------------------------------------------
// AVX2 + Scalar Memory & Compute Kernels (runtime dispatched!)
// ---------------------------------------------------------------------------

static volatile double g_sink = 0.0;

// Force each pass to read or write the complete working set even under -O3.
// Unlike a hardware fence this does not serialize the memory subsystem.
inline void compiler_barrier() {
#ifdef _MSC_VER
    _ReadWriteBarrier();
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
double kernel_read_avx2(const float* data, size_t count) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 acc4 = _mm256_setzero_ps();
    __m256 acc5 = _mm256_setzero_ps();
    __m256 acc6 = _mm256_setzero_ps();
    __m256 acc7 = _mm256_setzero_ps();
    size_t i = 0;
    size_t limit = count & ~size_t(63);
    for (; i < limit; i += 64) {
        acc0 = _mm256_add_ps(acc0, _mm256_load_ps(data + i));
        acc1 = _mm256_add_ps(acc1, _mm256_load_ps(data + i + 8));
        acc2 = _mm256_add_ps(acc2, _mm256_load_ps(data + i + 16));
        acc3 = _mm256_add_ps(acc3, _mm256_load_ps(data + i + 24));
        acc4 = _mm256_add_ps(acc4, _mm256_load_ps(data + i + 32));
        acc5 = _mm256_add_ps(acc5, _mm256_load_ps(data + i + 40));
        acc6 = _mm256_add_ps(acc6, _mm256_load_ps(data + i + 48));
        acc7 = _mm256_add_ps(acc7, _mm256_load_ps(data + i + 56));
    }
    acc0 = _mm256_add_ps(
        _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)),
        _mm256_add_ps(_mm256_add_ps(acc4, acc5), _mm256_add_ps(acc6, acc7)));
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc0);
    double sum = 0.0;
    for (int k = 0; k < 8; ++k) sum += tmp[k];
    for (; i < count; ++i) sum += data[i];
    return sum;
}

double kernel_read_scalar(const float* data, size_t count) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    size_t limit = count & ~size_t(3);
    for (; i < limit; i += 4) {
        s0 += data[i];
        s1 += data[i + 1];
        s2 += data[i + 2];
        s3 += data[i + 3];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; i < count; ++i) sum += data[i];
    return sum;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void kernel_copy_avx2(float* __restrict dst, const float* __restrict src, size_t count) {
    size_t i = 0;
    size_t limit = count & ~size_t(31);
    for (; i < limit; i += 32) {
        _mm256_store_ps(dst + i, _mm256_load_ps(src + i));
        _mm256_store_ps(dst + i + 8, _mm256_load_ps(src + i + 8));
        _mm256_store_ps(dst + i + 16, _mm256_load_ps(src + i + 16));
        _mm256_store_ps(dst + i + 24, _mm256_load_ps(src + i + 24));
    }
    for (; i < count; ++i) dst[i] = src[i];
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void kernel_triad_avx2(float* __restrict a, const float* __restrict b, const float* __restrict c,
                       float scalar, size_t count) {
    __m256 s = _mm256_set1_ps(scalar);
    size_t i = 0;
    size_t limit = count & ~size_t(31);
    for (; i < limit; i += 32) {
        _mm256_store_ps(a + i, _mm256_fmadd_ps(s, _mm256_load_ps(c + i), _mm256_load_ps(b + i)));
        _mm256_store_ps(a + i + 8, _mm256_fmadd_ps(s, _mm256_load_ps(c + i + 8), _mm256_load_ps(b + i + 8)));
        _mm256_store_ps(a + i + 16, _mm256_fmadd_ps(s, _mm256_load_ps(c + i + 16), _mm256_load_ps(b + i + 16)));
        _mm256_store_ps(a + i + 24, _mm256_fmadd_ps(s, _mm256_load_ps(c + i + 24), _mm256_load_ps(b + i + 24)));
    }
    for (; i < count; ++i) a[i] = b[i] + scalar * c[i];
}

// Empirical FP32 FMA peak compute kernel (12 independent YMM accumulators, zero RAM traffic)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
double kernel_fma_avx2(uint64_t iterations) {
    compiler_barrier();
    __m256 a0 = _mm256_set1_ps(1.0001f);
    __m256 a1 = _mm256_set1_ps(1.0002f);
    __m256 a2 = _mm256_set1_ps(1.0003f);
    __m256 a3 = _mm256_set1_ps(1.0004f);
    __m256 a4 = _mm256_set1_ps(1.0005f);
    __m256 a5 = _mm256_set1_ps(1.0006f);
    __m256 a6 = _mm256_set1_ps(1.0007f);
    __m256 a7 = _mm256_set1_ps(1.0008f);
    __m256 a8 = _mm256_set1_ps(1.0009f);
    __m256 a9 = _mm256_set1_ps(1.0010f);
    __m256 a10 = _mm256_set1_ps(1.0011f);
    __m256 a11 = _mm256_set1_ps(1.0012f);
    const __m256 m = _mm256_set1_ps(0.9999991f);
    const __m256 b = _mm256_set1_ps(0.0000013f);

    for (uint64_t i = 0; i < iterations; ++i) {
        a0 = _mm256_fmadd_ps(a0, m, b);
        a1 = _mm256_fmadd_ps(a1, m, b);
        a2 = _mm256_fmadd_ps(a2, m, b);
        a3 = _mm256_fmadd_ps(a3, m, b);
        a4 = _mm256_fmadd_ps(a4, m, b);
        a5 = _mm256_fmadd_ps(a5, m, b);
        a6 = _mm256_fmadd_ps(a6, m, b);
        a7 = _mm256_fmadd_ps(a7, m, b);
        a8 = _mm256_fmadd_ps(a8, m, b);
        a9 = _mm256_fmadd_ps(a9, m, b);
        a10 = _mm256_fmadd_ps(a10, m, b);
        a11 = _mm256_fmadd_ps(a11, m, b);
    }
    __m256 s = _mm256_add_ps(
        _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
        _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
    s = _mm256_add_ps(s, _mm256_add_ps(_mm256_add_ps(a8, a9), _mm256_add_ps(a10, a11)));
    alignas(32) float out[8];
    _mm256_store_ps(out, s);
    return out[0] + out[1] + out[2] + out[3] + out[4] + out[5] + out[6] + out[7];
}

double kernel_fma_scalar(uint64_t iterations) {
    compiler_barrier();
    float a0 = 1.0001f, a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
    float a4 = 1.0005f, a5 = 1.0006f, a6 = 1.0007f, a7 = 1.0008f;
    const float m = 0.9999991f, b = 0.0000013f;
    for (uint64_t i = 0; i < iterations; ++i) {
        a0 = a0 * m + b;
        a1 = a1 * m + b;
        a2 = a2 * m + b;
        a3 = a3 * m + b;
        a4 = a4 * m + b;
        a5 = a5 * m + b;
        a6 = a6 * m + b;
        a7 = a7 * m + b;
    }
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// ---------------------------------------------------------------------------
// 1. STREAM-style Memory Bandwidth Sweep
// ---------------------------------------------------------------------------

struct BwThreadPoint {
    int threads = 1;
    double read_median_gbs = 0.0;
    double read_min_gbs = 0.0;
    double read_max_gbs = 0.0;
    double copy_median_gbs = 0.0;
    double triad_median_gbs = 0.0;
    std::vector<double> read_samples, copy_samples, triad_samples;
};

struct BandwidthResult {
    size_t array_bytes = 0;
    int iterations = 0;
    std::string isa;
    std::vector<BwThreadPoint> sweep;
    double peak_read_gbs = 0.0;
    int peak_read_threads = 1;
    double peak_triad_gbs = 0.0;
    int peak_triad_threads = 1;
};

BandwidthResult run_bandwidth(const SimdInfo& simd, const std::vector<int>& thread_list,
                              size_t array_mb, int iterations) {
    BandwidthResult res;
    size_t array_bytes = array_mb * 1024ULL * 1024ULL;
    size_t count = array_bytes / sizeof(float);
    // Align count to multiple of 32 floats (128 bytes)
    count = (count / 32) * 32;
    array_bytes = count * sizeof(float);
    res.array_bytes = array_bytes;
    res.iterations = iterations;
    res.isa = (simd.avx2 && simd.fma) ? "AVX2+FMA" : (simd.avx2 ? "AVX2" : "Scalar");

    float* a = static_cast<float*>(aligned_alloc_64(array_bytes));
    float* b = static_cast<float*>(aligned_alloc_64(array_bytes));
    float* c = static_cast<float*>(aligned_alloc_64(array_bytes));
    if (!a || !b || !c) {
        aligned_free_64(a);
        aligned_free_64(b);
        aligned_free_64(c);
        throw std::runtime_error("Could not allocate the bandwidth working set");
    }

    // First-touch initialization across all cores
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(thread_list.back())
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
        a[i] = 1.0f;
        b[i] = 2.0f;
        c[i] = 3.0f;
    }

    bool use_avx2 = simd.avx2;
    bool use_fma = simd.avx2 && simd.fma;
    // Stream at least 256 MiB per timed sample (~10-20ms) so CPU clocks reach steady state
    const int inner_passes = std::max(1, static_cast<int>((256ULL * 1024ULL * 1024ULL + array_bytes - 1) / array_bytes));

    for (int t : thread_list) {
        if (t < 1) continue;
        BwThreadPoint pt;
        pt.threads = t;
        auto& read_gbs = pt.read_samples;
        auto& copy_gbs = pt.copy_samples;
        auto& triad_gbs = pt.triad_samples;

        // Helper to split cleanly into 64-float aligned chunks per thread
        auto run_read_once = [&]() -> double {
            double total = 0.0;
            auto t0 = Clock::now();
            for (int p = 0; p < inner_passes; ++p) {
                compiler_barrier();
#ifdef _OPENMP
                #pragma omp parallel num_threads(t) reduction(+:total)
                {
                    int tid = omp_get_thread_num();
                    int nt = omp_get_num_threads();
                    size_t chunk = (count / static_cast<size_t>(nt)) & ~size_t(63);
                    size_t start = static_cast<size_t>(tid) * chunk;
                    size_t len = (tid == nt - 1) ? (count - start) : chunk;
                    total += use_avx2 ? kernel_read_avx2(b + start, len)
                                      : kernel_read_scalar(b + start, len);
                }
#else
                total += use_avx2 ? kernel_read_avx2(b, count) : kernel_read_scalar(b, count);
#endif
            }
            double dt = seconds_since(t0);
            g_sink = total;
            double total_bytes = static_cast<double>(array_bytes) * static_cast<double>(inner_passes);
            return (dt > 0.0) ? (total_bytes / dt / 1e9) : 0.0;
        };

        auto run_copy_once = [&]() -> double {
            auto t0 = Clock::now();
            for (int p = 0; p < inner_passes; ++p) {
                compiler_barrier();
#ifdef _OPENMP
                #pragma omp parallel num_threads(t)
                {
                    int tid = omp_get_thread_num();
                    int nt = omp_get_num_threads();
                    size_t chunk = (count / static_cast<size_t>(nt)) & ~size_t(31);
                    size_t start = static_cast<size_t>(tid) * chunk;
                    size_t len = (tid == nt - 1) ? (count - start) : chunk;
                    if (use_avx2) {
                        kernel_copy_avx2(a + start, b + start, len);
                    } else {
                        for (size_t i = 0; i < len; ++i) a[start + i] = b[start + i];
                    }
                }
#else
                if (use_avx2) kernel_copy_avx2(a, b, count);
                else for (size_t i = 0; i < count; ++i) a[i] = b[i];
#endif
            }
            double dt = seconds_since(t0);
            g_sink = a[count / 2];
            double total_bytes = 2.0 * static_cast<double>(array_bytes) * static_cast<double>(inner_passes);
            return (dt > 0.0) ? (total_bytes / dt / 1e9) : 0.0;
        };

        auto run_triad_once = [&]() -> double {
            const float scalar = 3.14159f;
            auto t0 = Clock::now();
            for (int p = 0; p < inner_passes; ++p) {
                compiler_barrier();
#ifdef _OPENMP
                #pragma omp parallel num_threads(t)
                {
                    int tid = omp_get_thread_num();
                    int nt = omp_get_num_threads();
                    size_t chunk = (count / static_cast<size_t>(nt)) & ~size_t(31);
                    size_t start = static_cast<size_t>(tid) * chunk;
                    size_t len = (tid == nt - 1) ? (count - start) : chunk;
                    if (use_fma) {
                        kernel_triad_avx2(a + start, b + start, c + start, scalar, len);
                    } else {
                        for (size_t i = 0; i < len; ++i) {
                            a[start + i] = b[start + i] + scalar * c[start + i];
                        }
                    }
                }
#else
                if (use_fma) kernel_triad_avx2(a, b, c, scalar, count);
                else for (size_t i = 0; i < count; ++i) a[i] = b[i] + scalar * c[i];
#endif
            }
            double dt = seconds_since(t0);
            g_sink = a[count / 2];
            double total_bytes = 3.0 * static_cast<double>(array_bytes) * static_cast<double>(inner_passes);
            return (dt > 0.0) ? (total_bytes / dt / 1e9) : 0.0;
        };

        // Warmup 2 passes to stabilize clocks & OS thread pool
        run_read_once();
        run_read_once();
        run_copy_once();
        run_triad_once();

        for (int it = 0; it < iterations; ++it) {
            read_gbs.push_back(run_read_once());
            copy_gbs.push_back(run_copy_once());
            triad_gbs.push_back(run_triad_once());
        }

        pt.read_median_gbs = vec_median(read_gbs);
        pt.read_min_gbs = *std::min_element(read_gbs.begin(), read_gbs.end());
        pt.read_max_gbs = *std::max_element(read_gbs.begin(), read_gbs.end());
        pt.copy_median_gbs = vec_median(copy_gbs);
        pt.triad_median_gbs = vec_median(triad_gbs);
        res.sweep.push_back(pt);

        if (pt.read_median_gbs > res.peak_read_gbs) {
            res.peak_read_gbs = pt.read_median_gbs;
            res.peak_read_threads = pt.threads;
        }
        if (pt.triad_median_gbs > res.peak_triad_gbs) {
            res.peak_triad_gbs = pt.triad_median_gbs;
            res.peak_triad_threads = pt.threads;
        }
    }

    aligned_free_64(a);
    aligned_free_64(b);
    aligned_free_64(c);
    return res;
}

// ---------------------------------------------------------------------------
// 2. Cache Hierarchy Sweep (Sequential Read Bandwidth + Random Latency)
// ---------------------------------------------------------------------------

struct CachePoint {
    size_t size_kib = 0;
    double read_bw_gbs = 0.0;
    double latency_ns = 0.0;
};

static uint64_t xorshift64(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

std::vector<CachePoint> run_cache_sweep(const SimdInfo& simd, int iterations,
                                       [[maybe_unused]] const TopologyInfo& topology) {
    const std::vector<size_t> sizes_kib = {
        8, 16, 24, 32, 48, 64, 96, 128, 256, 512,
        1024, 1536, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 65536, 131072
    };
    const size_t max_bytes = 131072ULL * 1024ULL;
    float* buf = static_cast<float*>(aligned_alloc_64(max_bytes));
    // Pointer-chasing buffer: 64-byte stride (1 cache line per node)
    const size_t max_nodes = max_bytes / 64;
    uint32_t* next_idx = static_cast<uint32_t*>(aligned_alloc_64(max_bytes));
    std::vector<CachePoint> out;
    if (!buf || !next_idx) {
        aligned_free_64(buf);
        aligned_free_64(next_idx);
        throw std::runtime_error("Could not allocate the cache working set");
    }

#ifdef _WIN32
    // Use one allowed logical CPU in the highest available performance class.
    DWORD_PTR prev_mask = topology.cache_cpu_mask
        ? SetThreadAffinityMask(GetCurrentThread(), topology.cache_cpu_mask) : 0;
#endif
    size_t max_floats = max_bytes / sizeof(float);
    for (size_t i = 0; i < max_floats; ++i) {
        buf[i] = static_cast<float>(i & 255) * 0.001f;
    }

    bool use_avx2 = simd.avx2;
    std::vector<uint32_t> perm;

    for (size_t kib : sizes_kib) {
        size_t bytes = kib * 1024ULL;
        size_t count = bytes / sizeof(float);

        // --- A. Sequential Read Bandwidth (1 thread, stays resident at target cache level) ---
        // Target ~64 MiB per timed sample or at least one complete pass.
        size_t passes = std::max<size_t>(1, (64ULL * 1024ULL * 1024ULL) / bytes);
        if (passes > 4096) passes = 4096;

        // Warmup
        double warm = 0.0;
        for (size_t p = 0; p < std::min<size_t>(passes, 8); ++p) {
            compiler_barrier();
            warm += use_avx2 ? kernel_read_avx2(buf, count) : kernel_read_scalar(buf, count);
        }
        g_sink = warm;

        std::vector<double> bw_samples;
        for (int it = 0; it < iterations; ++it) {
            double total = 0.0;
            auto t0 = Clock::now();
            for (size_t p = 0; p < passes; ++p) {
                compiler_barrier();
                total += use_avx2 ? kernel_read_avx2(buf, count) : kernel_read_scalar(buf, count);
            }
            double dt = seconds_since(t0);
            g_sink = total;
            double total_bytes = static_cast<double>(bytes) * static_cast<double>(passes);
            bw_samples.push_back(dt > 0.0 ? (total_bytes / dt / 1e9) : 0.0);
        }

        // --- B. Pointer-Chasing Random Latency (Sattolo single cycle over 64-byte cache lines) ---
        size_t nodes = std::max<size_t>(16, std::min(bytes / 64, max_nodes));
        perm.resize(nodes);
        for (size_t i = 0; i < nodes; ++i) perm[i] = static_cast<uint32_t>(i);
        uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (kib * 2654435761ULL);
        // Sattolo's algorithm produces a single random Hamiltonian cycle!
        for (size_t i = nodes - 1; i > 0; --i) {
            size_t j = static_cast<size_t>(xorshift64(rng) % i);
            std::swap(perm[i], perm[j]);
        }
        // Store next node index at cache-line offset (stride = 16 uint32_t = 64 bytes)
        for (size_t i = 0; i < nodes; ++i) {
            next_idx[i * 16] = perm[i] * 16;
        }

        // Traverse the whole cycle at least once so the measured footprint
        // corresponds to the advertised size even for the 128 MiB working set.
        uint64_t steps = (kib <= 1024) ? 2000000ULL : (kib <= 16384 ? 800000ULL : 250000ULL);
        steps = std::max<uint64_t>(steps, nodes);
        steps = ((steps + 15) / 16) * 16;

        // Warmup chase
        uint32_t idx = 0;
        for (uint64_t s = 0; s < std::min<uint64_t>(steps / 4, nodes * 2); ++s) {
            idx = next_idx[idx];
        }

        std::vector<double> lat_samples;
        for (int it = 0; it < iterations; ++it) {
            auto t0 = Clock::now();
            for (uint64_t s = 0; s < steps; s += 16) {
                idx = next_idx[idx]; idx = next_idx[idx];
                idx = next_idx[idx]; idx = next_idx[idx];
                idx = next_idx[idx]; idx = next_idx[idx];
                idx = next_idx[idx]; idx = next_idx[idx];
                idx = next_idx[idx]; idx = next_idx[idx];
                idx = next_idx[idx]; idx = next_idx[idx];
                idx = next_idx[idx]; idx = next_idx[idx];
                idx = next_idx[idx]; idx = next_idx[idx];
            }
            double dt = seconds_since(t0);
            g_sink = static_cast<double>(idx);
            lat_samples.push_back((dt * 1e9) / static_cast<double>(steps));
        }

        CachePoint cp;
        cp.size_kib = kib;
        cp.read_bw_gbs = vec_median(bw_samples);
        cp.latency_ns = vec_median(lat_samples);
        out.push_back(cp);
    }

    aligned_free_64(buf);
    aligned_free_64(next_idx);
#ifdef _WIN32
    if (prev_mask != 0) SetThreadAffinityMask(GetCurrentThread(), prev_mask);
#endif
    return out;
}

// ---------------------------------------------------------------------------
// 3. Empirical Peak FP32 FMA Compute Benchmark
// ---------------------------------------------------------------------------

struct ComputePoint {
    int threads = 1;
    double gflops = 0.0;
    std::vector<double> samples;
};

struct ComputeResult {
    std::string isa;
    double single_thread_gflops = 0.0;
    double peak_gflops = 0.0;
    int peak_threads = 1;
    std::vector<ComputePoint> sweep;
};

ComputeResult run_compute(const SimdInfo& simd, const std::vector<int>& thread_list) {
    ComputeResult res;
    bool use_avx2_fma = simd.avx2 && simd.fma;
    res.isa = use_avx2_fma ? "AVX2+FMA (FP32)" : "Scalar (FP32)";

    // AVX2+FMA: 12 instructions * 8 floats * 2 FLOPs = 192 FLOPs per loop iteration
    // Scalar: 8 ops * 2 FLOPs = 16 FLOPs per loop iteration
    const uint64_t iters = use_avx2_fma ? 40000000ULL : 50000000ULL;
    const double flops_per_iter = use_avx2_fma ? 192.0 : 16.0;

    // Short warmup
    g_sink = use_avx2_fma ? kernel_fma_avx2(2000000ULL) : kernel_fma_scalar(2000000ULL);

    for (int t : thread_list) {
        if (t < 1) continue;
        std::vector<double> samples;
        for (int rep = 0; rep < 3; ++rep) {
            double total = 0.0;
            auto t0 = Clock::now();
#ifdef _OPENMP
            #pragma omp parallel num_threads(t) reduction(+:total)
            {
                total += use_avx2_fma ? kernel_fma_avx2(iters) : kernel_fma_scalar(iters);
            }
#else
            total = use_avx2_fma ? kernel_fma_avx2(iters) : kernel_fma_scalar(iters);
#endif
            double dt = seconds_since(t0);
            g_sink = total;
            double total_flops = static_cast<double>(t) * static_cast<double>(iters) * flops_per_iter;
            samples.push_back(dt > 0.0 ? (total_flops / dt / 1e9) : 0.0);
        }
        double med = vec_median(samples);
        res.sweep.push_back({t, med, samples});
        if (t == 1) res.single_thread_gflops = med;
        if (med > res.peak_gflops) {
            res.peak_gflops = med;
            res.peak_threads = t;
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// JSON Serialization
// ---------------------------------------------------------------------------

void write_simd_json(std::ostream& os, const SimdInfo& s) {
    os << "{"
       << "\"vendor\":\"" << json_escape(s.vendor) << "\","
       << "\"brand\":\"" << json_escape(s.brand) << "\","
       << "\"simd_width_bits\":" << s.simd_width_bits << ","
       << "\"base_mhz\":" << s.base_mhz << ","
       << "\"max_mhz\":" << s.max_mhz << ","
       << "\"flags\":{"
       << "\"SSE4.2\":" << (s.sse4_2 ? "true" : "false") << ","
       << "\"AVX\":" << (s.avx ? "true" : "false") << ","
       << "\"AVX2\":" << (s.avx2 ? "true" : "false") << ","
       << "\"FMA\":" << (s.fma ? "true" : "false") << ","
       << "\"F16C\":" << (s.f16c ? "true" : "false") << ","
       << "\"AVX-VNNI\":" << (s.avx_vnni ? "true" : "false") << ","
       << "\"AVX-512F\":" << (s.avx512f ? "true" : "false") << ","
       << "\"AVX-512BW\":" << (s.avx512bw ? "true" : "false") << ","
       << "\"AVX-512VL\":" << (s.avx512vl ? "true" : "false") << ","
       << "\"AVX-512VNNI\":" << (s.avx512_vnni ? "true" : "false") << ","
       << "\"AMX\":" << (s.amx ? "true" : "false")
       << "}}";
}

void write_topology_json(std::ostream& os, const TopologyInfo& t) {
    os << "{"
       << "\"physical_cores\":" << t.physical_cores << ","
       << "\"logical_threads\":" << t.logical_threads << ","
       << "\"hybrid\":" << (t.hybrid ? "true" : "false") << ","
       << "\"core_classes\":[";
    for (size_t i = 0; i < t.core_classes.size(); ++i) {
        const auto& c = t.core_classes[i];
        if (i) os << ",";
        os << "{\"efficiency_class\":" << c.efficiency_class
           << ",\"physical_cores\":" << c.physical_cores
           << ",\"logical_threads\":" << c.logical_threads
           << ",\"smt\":" << (c.smt ? "true" : "false") << "}";
    }
    os << "],\"caches\":[";
    for (size_t i = 0; i < t.caches.size(); ++i) {
        const auto& c = t.caches[i];
        if (i) os << ",";
        os << "{\"level\":" << c.level
           << ",\"type\":\"" << c.type << "\""
           << ",\"size_bytes\":" << c.size_bytes
           << ",\"line_size\":" << c.line_size
           << ",\"associativity\":" << c.associativity
           << ",\"instances\":" << c.instances << "}";
    }
    os << "]}";
}

void write_samples(std::ostream& os, const std::vector<double>& samples) {
    os << "[";
    for (size_t i = 0; i < samples.size(); ++i) {
        if (i) os << ",";
        os << samples[i];
    }
    os << "]";
}

void write_bandwidth_json(std::ostream& os, const BandwidthResult& b) {
    os << "{"
       << "\"array_bytes\":" << b.array_bytes << ","
       << "\"iterations\":" << b.iterations << ","
       << "\"isa\":\"" << json_escape(b.isa) << "\","
       << "\"peak_read_gbs\":" << b.peak_read_gbs << ","
       << "\"peak_read_threads\":" << b.peak_read_threads << ","
       << "\"peak_triad_gbs\":" << b.peak_triad_gbs << ","
       << "\"peak_triad_threads\":" << b.peak_triad_threads << ","
       << "\"sweep\":[";
    for (size_t i = 0; i < b.sweep.size(); ++i) {
        const auto& p = b.sweep[i];
        if (i) os << ",";
        os << "{\"threads\":" << p.threads
           << ",\"read_gbs\":" << p.read_median_gbs
           << ",\"read_min_gbs\":" << p.read_min_gbs
           << ",\"read_max_gbs\":" << p.read_max_gbs
           << ",\"copy_gbs\":" << p.copy_median_gbs
           << ",\"triad_gbs\":" << p.triad_median_gbs << ",\"read_samples_gbs\":";
        write_samples(os, p.read_samples);
        os << ",\"copy_samples_gbs\":";
        write_samples(os, p.copy_samples);
        os << ",\"triad_samples_gbs\":";
        write_samples(os, p.triad_samples);
        os << "}";
    }
    os << "]}";
}

void write_cache_json(std::ostream& os, const std::vector<CachePoint>& pts) {
    os << "[";
    for (size_t i = 0; i < pts.size(); ++i) {
        if (i) os << ",";
        os << "{\"size_kib\":" << pts[i].size_kib
           << ",\"read_bw_gbs\":" << pts[i].read_bw_gbs
           << ",\"latency_ns\":" << pts[i].latency_ns << "}";
    }
    os << "]";
}

void write_compute_json(std::ostream& os, const ComputeResult& c) {
    os << "{"
       << "\"isa\":\"" << json_escape(c.isa) << "\","
       << "\"single_thread_gflops\":" << c.single_thread_gflops << ","
       << "\"peak_gflops\":" << c.peak_gflops << ","
       << "\"peak_threads\":" << c.peak_threads << ","
       << "\"sweep\":[";
    for (size_t i = 0; i < c.sweep.size(); ++i) {
        if (i) os << ",";
        os << "{\"threads\":" << c.sweep[i].threads
           << ",\"gflops\":" << c.sweep[i].gflops << ",\"samples_gflops\":";
        write_samples(os, c.sweep[i].samples);
        os << "}";
    }
    os << "]}";
}

int parse_number(const std::string& s, int low, int high, const std::string& option) {
    int value = 0;
    auto result = std::from_chars(s.data(), s.data() + s.size(), value);
    if (result.ec != std::errc{} || result.ptr != s.data() + s.size() || value < low || value > high) {
        throw std::invalid_argument(option + " expects an integer in " + std::to_string(low)
                                    + ".." + std::to_string(high));
    }
    return value;
}

std::vector<int> parse_threads(const std::string& s, int max_threads) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int v = parse_number(item, 1, max_threads, "--threads");
        if (std::find(out.begin(), out.end(), v) == out.end()) out.push_back(v);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<int> default_threads(int logical, int physical) {
    std::vector<int> candidates = {1, 2, 4, 6, 8, 12, 16, 24, 32};
    std::vector<int> out;
    for (int c : candidates) {
        if (c <= logical) out.push_back(c);
    }
    if (physical > 0 && physical <= logical &&
        std::find(out.begin(), out.end(), physical) == out.end()) {
        out.push_back(physical);
    }
    if (logical > 0 && std::find(out.begin(), out.end(), logical) == out.end()) {
        out.push_back(logical);
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace

int main(int argc, char** argv) try {
    bool do_info = false, do_bw = false, do_cache = false, do_compute = false;
    size_t array_mb = 128;
    int bw_iters = 5;
    int cache_iters = 3;
    std::string threads_arg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--info") do_info = true;
        else if (a == "--bandwidth") do_bw = true;
        else if (a == "--cache") do_cache = true;
        else if (a == "--compute") do_compute = true;
        else if (a == "--all") { do_info = do_bw = do_cache = do_compute = true; }
        else if (a == "--size-mb" && i + 1 < argc) array_mb = parse_number(argv[++i], 16, 1024, a);
        else if (a == "--iters" && i + 1 < argc) bw_iters = parse_number(argv[++i], 1, 100, a);
        else if (a == "--cache-iters" && i + 1 < argc) cache_iters = parse_number(argv[++i], 1, 100, a);
        else if (a == "--threads" && i + 1 < argc) {
            threads_arg = argv[++i];
            if (threads_arg.empty() || threads_arg.back() == ',') {
                throw std::invalid_argument("--threads expects a comma-separated list");
            }
        } else throw std::invalid_argument("Unknown option or missing value: " + a);
    }

    if (!do_info && !do_bw && !do_cache && !do_compute) {
        do_info = true;
    }

    SimdInfo simd = detect_simd();
    TopologyInfo topo = detect_topology();

    int logical = 1;
#ifdef _OPENMP
    omp_set_dynamic(0);
    logical = std::min(omp_get_num_procs(), omp_get_thread_limit());
    if (topo.logical_threads > 0) logical = std::min(logical, topo.logical_threads);
#endif
    int physical = topo.physical_cores > 0 ? topo.physical_cores : logical;
    std::vector<int> threads = threads_arg.empty()
                                   ? default_threads(logical, physical)
                                   : parse_threads(threads_arg, logical);
#ifdef _OPENMP
    if (do_bw || do_compute) {
        // Never attribute a single thread's work to a larger requested team.
        for (int n : threads) {
            int actual = 0;
            #pragma omp parallel num_threads(n)
            {
                #pragma omp single
                actual = omp_get_num_threads();
            }
            if (actual != n) throw std::runtime_error("OpenMP could not create the requested team");
        }
    }
#endif

    std::cout.setf(std::ios::fixed);
    std::cout.precision(3);

    std::cout << "{\"engine\":\"native-c++\",\"openmp\":";
#ifdef _OPENMP
    std::cout << "true";
#else
    std::cout << "false";
#endif

    if (do_info) {
        std::cout << ",\"simd\":";
        write_simd_json(std::cout, simd);
        std::cout << ",\"topology\":";
        write_topology_json(std::cout, topo);
    }
    if (do_bw) {
        BandwidthResult bw = run_bandwidth(simd, threads, array_mb, bw_iters);
        std::cout << ",\"bandwidth\":";
        write_bandwidth_json(std::cout, bw);
    }
    if (do_cache) {
        auto cache_pts = run_cache_sweep(simd, cache_iters, topo);
        std::cout << ",\"cache_sweep\":";
        write_cache_json(std::cout, cache_pts);
    }
    if (do_compute) {
        std::vector<int> c_threads;
        for (int t : threads) {
            if (!threads_arg.empty() || t == 1 || t == 4 || t == 8 || t == physical || t == logical) {
                if (std::find(c_threads.begin(), c_threads.end(), t) == c_threads.end()) {
                    c_threads.push_back(t);
                }
            }
        }
        if (c_threads.empty()) c_threads = threads;
        ComputeResult comp = run_compute(simd, c_threads);
        std::cout << ",\"compute\":";
        write_compute_json(std::cout, comp);
    }
    std::cout << "}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
}
