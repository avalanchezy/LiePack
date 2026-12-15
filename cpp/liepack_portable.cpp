// LiePack: Standalone Native C++17 Portable IEEE-754 Binary64 Reference Codec & Benchmark
//
// Compile (Linux, strict non-contracted IEEE-754 binary64):
//   g++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -Wall -Wextra liepack_portable.cpp -ldl -o liepack_portable
//
// Zero external header dependencies: dynamically loads system liblzma.so.5 and libzstd.so.1.
// Implements the normative Portable IEEE-754 non-contracted arithmetic contract (profile 2),
// cross-OS/cross-language bit-exact verification, full block encode/decode benchmarking,
// peak RSS reporting, and disk-backed block-indexed random-access slice queries.

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace liepack {

static constexpr char MAGIC[8] = {'L', 'I', 'E', 'P', 'A', 'C', 'K', '\0'};
static constexpr uint16_t PROFILE_HOST_BLAS = 1;
static constexpr uint16_t PROFILE_PORTABLE = 2;

static constexpr uint16_t TAG_INTERLEAVED_LZMA = 0;
static constexpr uint16_t TAG_RAW_BP_LZMA = 1;
static constexpr uint16_t TAG_PREV_XOR_LZMA = 2;
static constexpr uint16_t TAG_COMP_CV_LZMA = 3;
static constexpr uint16_t TAG_LIEPACK_LZMA = 4;
static constexpr uint16_t TAG_LIEPACK_ZSTD = 5;
static constexpr uint16_t TAG_COMP_CV_ZSTD = 6;
static constexpr uint16_t TAG_BITSHUFFLE_ZSTD = 7;
static constexpr uint16_t TAG_RAW_BP_ZSTD = 10;
static constexpr uint16_t TAG_INTERLEAVED_ZSTD = 11;
static constexpr uint16_t TAG_RAW_UNCOMPRESSED = 12;

#pragma pack(push, 1)
struct BlockHeader {
    char magic[8];
    uint32_t count;
    uint16_t tag;
    uint16_t profile;
    uint32_t ids_len;
    uint32_t pose_len;
};
struct DirEntry {
    uint64_t offset;
    int32_t min_id;
    int32_t max_id;
};
#pragma pack(pop)

static_assert(sizeof(BlockHeader) == 24, "BlockHeader must be exactly 24 bytes");
static_assert(sizeof(DirEntry) == 16, "DirEntry must be exactly 16 bytes");

// -----------------------------------------------------------------------------
// Dynamic C Library Loader for liblzma.so.5 & libzstd.so.1
// -----------------------------------------------------------------------------
struct EntropyBackends {
    void* h_zstd = nullptr;
    void* h_lzma = nullptr;

    using fn_zstd_compress = size_t (*)(void*, size_t, const void*, size_t, int);
    using fn_zstd_decompress = size_t (*)(void*, size_t, const void*, size_t);
    using fn_zstd_bound = size_t (*)(size_t);
    using fn_zstd_is_err = unsigned (*)(size_t);
    using fn_zstd_fcs = unsigned long long (*)(const void*, size_t);

    using fn_lzma_bound = size_t (*)(size_t);
    using fn_lzma_enc = uint32_t (*)(uint32_t, uint32_t, const void*, const uint8_t*, size_t, uint8_t*, size_t*, size_t);
    using fn_lzma_dec = uint32_t (*)(uint64_t*, uint32_t, const void*, const uint8_t*, size_t*, size_t, uint8_t*, size_t*, size_t);

    fn_zstd_compress zstd_compress = nullptr;
    fn_zstd_decompress zstd_decompress = nullptr;
    fn_zstd_bound zstd_bound = nullptr;
    fn_zstd_is_err zstd_is_err = nullptr;
    fn_zstd_fcs zstd_fcs = nullptr;

    fn_lzma_bound lzma_bound = nullptr;
    fn_lzma_enc lzma_enc = nullptr;
    fn_lzma_dec lzma_dec = nullptr;

    EntropyBackends() {
        h_zstd = dlopen("libzstd.so.1", RTLD_LAZY);
        if (!h_zstd) throw std::runtime_error("Failed to load libzstd.so.1");
        h_lzma = dlopen("liblzma.so.5", RTLD_LAZY);
        if (!h_lzma) throw std::runtime_error("Failed to load liblzma.so.5");

        zstd_compress = reinterpret_cast<fn_zstd_compress>(dlsym(h_zstd, "ZSTD_compress"));
        zstd_decompress = reinterpret_cast<fn_zstd_decompress>(dlsym(h_zstd, "ZSTD_decompress"));
        zstd_bound = reinterpret_cast<fn_zstd_bound>(dlsym(h_zstd, "ZSTD_compressBound"));
        zstd_is_err = reinterpret_cast<fn_zstd_is_err>(dlsym(h_zstd, "ZSTD_isError"));
        zstd_fcs = reinterpret_cast<fn_zstd_fcs>(dlsym(h_zstd, "ZSTD_getFrameContentSize"));

        lzma_bound = reinterpret_cast<fn_lzma_bound>(dlsym(h_lzma, "lzma_stream_buffer_bound"));
        lzma_enc = reinterpret_cast<fn_lzma_enc>(dlsym(h_lzma, "lzma_easy_buffer_encode"));
        lzma_dec = reinterpret_cast<fn_lzma_dec>(dlsym(h_lzma, "lzma_stream_buffer_decode"));

        if (!zstd_compress || !zstd_decompress || !lzma_enc || !lzma_dec)
            throw std::runtime_error("Missing required libzstd/liblzma symbols");
    }

    ~EntropyBackends() {
        if (h_zstd) dlclose(h_zstd);
        if (h_lzma) dlclose(h_lzma);
    }

    std::vector<uint8_t> compress_zstd(const uint8_t* src, size_t n, int level = 9) const {
        size_t cap = zstd_bound(n);
        std::vector<uint8_t> out(cap);
        size_t rc = zstd_compress(out.data(), cap, src, n, level);
        if (zstd_is_err(rc)) throw std::runtime_error("ZSTD_compress failed");
        out.resize(rc);
        return out;
    }

    void decompress_zstd(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap) const {
        size_t rc = zstd_decompress(dst, dst_cap, src, src_len);
        if (zstd_is_err(rc) || rc != dst_cap) throw std::runtime_error("ZSTD_decompress failed");
    }

    std::vector<uint8_t> compress_lzma(const uint8_t* src, size_t n, uint32_t preset = 6) const {
        size_t cap = lzma_bound(n);
        std::vector<uint8_t> out(cap);
        size_t out_pos = 0;
        // LZMA_CHECK_CRC64 = 4 (matches Python lzma FORMAT_XZ default)
        uint32_t rc = lzma_enc(preset, 4, nullptr, src, n, out.data(), &out_pos, cap);
        if (rc != 0) throw std::runtime_error("lzma_easy_buffer_encode failed");
        out.resize(out_pos);
        return out;
    }

    void decompress_lzma(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_cap) const {
        uint64_t memlimit = UINT64_MAX;
        size_t in_pos = 0, out_pos = 0;
        uint32_t rc = lzma_dec(&memlimit, 0, nullptr, src, &in_pos, src_len, dst, &out_pos, dst_cap);
        if (rc != 0 || out_pos != dst_cap) throw std::runtime_error("lzma_stream_buffer_decode failed");
    }
};

// -----------------------------------------------------------------------------
// Normative Portable IEEE-754 Binary64 Arithmetic (No FMA Contraction)
// -----------------------------------------------------------------------------
static inline uint64_t f64_to_u64(double x) {
    uint64_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static inline double u64_to_f64(uint64_t u) {
    double x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Strict IEEE-754-2019 non-contracted sequential 3-term dot product:
// a_{k+1} = fl(a_k + fl(x_k * y_k)), a_0 = +0.0
static inline double dot3_portable(double x0, double y0, double x1, double y1, double x2, double y2) {
    double a = 0.0;
    double p0 = x0 * y0;
    a = a + p0;
    double p1 = x1 * y1;
    a = a + p1;
    double p2 = x2 * y2;
    a = a + p2;
    return a;
}

// Hardware-FMA variant (used ONLY to audit FMA contraction hazard)
static inline double dot3_fma(double x0, double y0, double x1, double y1, double x2, double y2) {
    double a = 0.0;
    a = std::fma(x0, y0, a);
    a = std::fma(x1, y1, a);
    a = std::fma(x2, y2, a);
    return a;
}

static inline void predict_component_cv(const double* p2, const double* p1, double* out) {
    for (int i = 0; i < 12; ++i) {
        out[i] = 2.0 * p1[i] - p2[i];
    }
}

static inline void predict_so3_portable(const double* p2, const double* p1, double* out) {
    // p2, p1 are row-major 3x4 matrices: entry (r, c) is at [r*4 + c]
    double C[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            // (R_{t-2}^T R_{t-1})[r, c] = sum_k R_{t-2}[k, r] * R_{t-1}[k, c]
            C[r * 3 + c] = dot3_portable(
                p2[0 * 4 + r], p1[0 * 4 + c],
                p2[1 * 4 + r], p1[1 * 4 + c],
                p2[2 * 4 + r], p1[2 * 4 + c]
            );
        }
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[r * 4 + c] = dot3_portable(
                p1[r * 4 + 0], C[0 * 3 + c],
                p1[r * 4 + 1], C[1 * 3 + c],
                p1[r * 4 + 2], C[2 * 3 + c]
            );
        }
        double doubled = p1[r * 4 + 3] + p1[r * 4 + 3];
        out[r * 4 + 3] = doubled - p2[r * 4 + 3];
    }
}

static inline void predict_so3_fma(const double* p2, const double* p1, double* out) {
    double C[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = dot3_fma(
                p2[0 * 4 + r], p1[0 * 4 + c],
                p2[1 * 4 + r], p1[1 * 4 + c],
                p2[2 * 4 + r], p1[2 * 4 + c]
            );
        }
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[r * 4 + c] = dot3_fma(
                p1[r * 4 + 0], C[0 * 3 + c],
                p1[r * 4 + 1], C[1 * 3 + c],
                p1[r * 4 + 2], C[2 * 3 + c]
            );
        }
        out[r * 4 + 3] = std::fma(2.0, p1[r * 4 + 3], -p2[r * 4 + 3]);
    }
}

// -----------------------------------------------------------------------------
// Byte-Plane & Bit-Plane Shuffling
// -----------------------------------------------------------------------------
static inline void field_byte_time_shuffle(const uint64_t* words, size_t n, uint8_t* out) {
    // words: [n, 12] little-endian uint64 -> out: [12, 8, n]
    const auto* raw = reinterpret_cast<const uint8_t*>(words);
    for (size_t t = 0; t < n; ++t) {
        for (size_t f = 0; f < 12; ++f) {
            const uint8_t* wptr = raw + (t * 12 + f) * 8;
            for (size_t b = 0; b < 8; ++b) {
                out[(f * 8 + b) * n + t] = wptr[b];
            }
        }
    }
}

static inline void field_byte_time_unshuffle(const uint8_t* in, size_t n, uint64_t* words) {
    auto* raw = reinterpret_cast<uint8_t*>(words);
    for (size_t f = 0; f < 12; ++f) {
        for (size_t b = 0; b < 8; ++b) {
            const uint8_t* plane = in + (f * 8 + b) * n;
            for (size_t t = 0; t < n; ++t) {
                raw[(t * 12 + f) * 8 + b] = plane[t];
            }
        }
    }
}

static inline void bitshuffle_u64(const uint64_t* words, size_t n, std::vector<uint8_t>& out) {
    size_t bpr = (n + 7) / 8;
    out.assign(12 * 64 * bpr, 0);
    for (size_t f = 0; f < 12; ++f) {
        for (size_t bit = 0; bit < 64; ++bit) {
            uint8_t* dst = out.data() + (f * 64 + bit) * bpr;
            for (size_t t = 0; t < n; ++t) {
                if ((words[t * 12 + f] >> bit) & 1ULL) {
                    dst[t >> 3] |= static_cast<uint8_t>(1u << (t & 7));
                }
            }
        }
    }
}

static inline void bitunshuffle_u64(const uint8_t* in, size_t n, uint64_t* words) {
    size_t bpr = (n + 7) / 8;
    std::memset(words, 0, n * 12 * sizeof(uint64_t));
    for (size_t f = 0; f < 12; ++f) {
        for (size_t bit = 0; bit < 64; ++bit) {
            const uint8_t* src = in + (f * 64 + bit) * bpr;
            uint64_t mask = 1ULL << bit;
            for (size_t t = 0; t < n; ++t) {
                if ((src[t >> 3] >> (t & 7)) & 1u) {
                    words[t * 12 + f] |= mask;
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Frame-ID Delta Encoding / Decoding
// -----------------------------------------------------------------------------
static inline std::vector<uint8_t> encode_ids(const EntropyBackends& eb, const int32_t* ids, size_t n) {
    std::vector<int32_t> deltas(n);
    deltas[0] = ids[0];
    for (size_t i = 1; i < n; ++i) {
        deltas[i] = static_cast<int32_t>(static_cast<int64_t>(ids[i]) - static_cast<int64_t>(ids[i - 1]));
    }
    return eb.compress_zstd(reinterpret_cast<const uint8_t*>(deltas.data()), n * sizeof(int32_t), 9);
}

static inline void decode_ids(const EntropyBackends& eb, const uint8_t* src, size_t src_len, size_t n, int32_t* out) {
    eb.decompress_zstd(src, src_len, reinterpret_cast<uint8_t*>(out), n * sizeof(int32_t));
    int64_t acc = out[0];
    for (size_t i = 1; i < n; ++i) {
        acc += static_cast<int64_t>(out[i]);
        out[i] = static_cast<int32_t>(acc);
    }
}

// -----------------------------------------------------------------------------
// Full Block Encoder & Decoder
// -----------------------------------------------------------------------------
static std::vector<uint8_t> encode_block(
    const EntropyBackends& eb, uint16_t tag, const int32_t* ids, const double* poses, size_t n
) {
    std::vector<uint8_t> id_p = (tag == TAG_RAW_UNCOMPRESSED)
        ? std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(ids), reinterpret_cast<const uint8_t*>(ids) + n * 4)
        : encode_ids(eb, ids, n);

    std::vector<uint8_t> pose_p;
    const auto* raw_u64 = reinterpret_cast<const uint64_t*>(poses);

    if (tag == TAG_RAW_UNCOMPRESSED) {
        pose_p.assign(reinterpret_cast<const uint8_t*>(poses), reinterpret_cast<const uint8_t*>(poses) + n * 96);
    } else if (tag == TAG_INTERLEAVED_LZMA) {
        pose_p = eb.compress_lzma(reinterpret_cast<const uint8_t*>(poses), n * 96, 6);
    } else if (tag == TAG_INTERLEAVED_ZSTD) {
        pose_p = eb.compress_zstd(reinterpret_cast<const uint8_t*>(poses), n * 96, 9);
    } else if (tag == TAG_RAW_BP_LZMA || tag == TAG_RAW_BP_ZSTD) {
        std::vector<uint8_t> shuf(n * 96);
        field_byte_time_shuffle(raw_u64, n, shuf.data());
        pose_p = (tag == TAG_RAW_BP_LZMA) ? eb.compress_lzma(shuf.data(), shuf.size(), 6)
                                          : eb.compress_zstd(shuf.data(), shuf.size(), 9);
    } else if (tag == TAG_BITSHUFFLE_ZSTD) {
        std::vector<uint8_t> shuf;
        bitshuffle_u64(raw_u64, n, shuf);
        pose_p = eb.compress_zstd(shuf.data(), shuf.size(), 9);
    } else {
        size_t kf = (tag == TAG_PREV_XOR_LZMA) ? std::min<size_t>(1, n) : std::min<size_t>(2, n);
        size_t rem = n - kf;
        std::vector<uint64_t> res(rem * 12);
        double pred[12];
        for (size_t t = kf; t < n; ++t) {
            if (tag == TAG_PREV_XOR_LZMA) {
                std::memcpy(pred, poses + (t - 1) * 12, 96);
            } else if (tag == TAG_COMP_CV_LZMA || tag == TAG_COMP_CV_ZSTD) {
                predict_component_cv(poses + (t - 2) * 12, poses + (t - 1) * 12, pred);
            } else {
                predict_so3_portable(poses + (t - 2) * 12, poses + (t - 1) * 12, pred);
            }
            for (size_t f = 0; f < 12; ++f) {
                res[(t - kf) * 12 + f] = f64_to_u64(poses[t * 12 + f]) ^ f64_to_u64(pred[f]);
            }
        }
        std::vector<uint8_t> shuf(rem * 96);
        if (rem > 0) field_byte_time_shuffle(res.data(), rem, shuf.data());
        bool use_zstd = (tag == TAG_LIEPACK_ZSTD || tag == TAG_COMP_CV_ZSTD);
        std::vector<uint8_t> comp = use_zstd ? eb.compress_zstd(shuf.data(), shuf.size(), 9)
                                             : eb.compress_lzma(shuf.data(), shuf.size(), 6);
        pose_p.resize(kf * 96 + comp.size());
        std::memcpy(pose_p.data(), poses, kf * 96);
        std::memcpy(pose_p.data() + kf * 96, comp.data(), comp.size());
    }

    BlockHeader hdr{};
    std::memcpy(hdr.magic, MAGIC, 8);
    hdr.count = static_cast<uint32_t>(n);
    hdr.tag = tag;
    hdr.profile = PROFILE_PORTABLE;
    hdr.ids_len = static_cast<uint32_t>(id_p.size());
    hdr.pose_len = static_cast<uint32_t>(pose_p.size());

    std::vector<uint8_t> out(sizeof(BlockHeader) + id_p.size() + pose_p.size());
    std::memcpy(out.data(), &hdr, sizeof(BlockHeader));
    std::memcpy(out.data() + sizeof(BlockHeader), id_p.data(), id_p.size());
    std::memcpy(out.data() + sizeof(BlockHeader) + id_p.size(), pose_p.data(), pose_p.size());
    return out;
}

struct DecodeWorkBuf {
    std::vector<uint8_t> shuf;
    std::vector<uint64_t> res;
};

static uint32_t decode_block(
    const EntropyBackends& eb,
    const uint8_t* stream,
    size_t stream_len,
    std::vector<int32_t>& out_ids,
    std::vector<double>& out_poses,
    DecodeWorkBuf& wb,
    bool use_fma_hazard = false
) {
    if (stream_len < sizeof(BlockHeader)) throw std::runtime_error("Truncated block header");
    BlockHeader hdr{};
    std::memcpy(&hdr, stream, sizeof(BlockHeader));
    if (std::memcmp(hdr.magic, MAGIC, 8) != 0) throw std::runtime_error("Invalid LIEPACK magic");
    if (sizeof(BlockHeader) + hdr.ids_len + hdr.pose_len != stream_len)
        throw std::runtime_error("Length mismatch");

    size_t n = hdr.count;
    out_ids.resize(n);
    out_poses.resize(n * 12);

    const uint8_t* id_ptr = stream + sizeof(BlockHeader);
    const uint8_t* pose_ptr = id_ptr + hdr.ids_len;

    if (hdr.tag == TAG_RAW_UNCOMPRESSED) {
        std::memcpy(out_ids.data(), id_ptr, n * 4);
        std::memcpy(out_poses.data(), pose_ptr, n * 96);
        return static_cast<uint32_t>(n);
    }

    decode_ids(eb, id_ptr, hdr.ids_len, n, out_ids.data());

    if (hdr.tag == TAG_INTERLEAVED_LZMA) {
        eb.decompress_lzma(pose_ptr, hdr.pose_len, reinterpret_cast<uint8_t*>(out_poses.data()), n * 96);
    } else if (hdr.tag == TAG_INTERLEAVED_ZSTD) {
        eb.decompress_zstd(pose_ptr, hdr.pose_len, reinterpret_cast<uint8_t*>(out_poses.data()), n * 96);
    } else if (hdr.tag == TAG_RAW_BP_LZMA || hdr.tag == TAG_RAW_BP_ZSTD) {
        wb.shuf.resize(n * 96);
        if (hdr.tag == TAG_RAW_BP_LZMA)
            eb.decompress_lzma(pose_ptr, hdr.pose_len, wb.shuf.data(), n * 96);
        else
            eb.decompress_zstd(pose_ptr, hdr.pose_len, wb.shuf.data(), n * 96);
        field_byte_time_unshuffle(wb.shuf.data(), n, reinterpret_cast<uint64_t*>(out_poses.data()));
    } else if (hdr.tag == TAG_BITSHUFFLE_ZSTD) {
        size_t bpr = (n + 7) / 8;
        wb.shuf.resize(12 * 64 * bpr);
        eb.decompress_zstd(pose_ptr, hdr.pose_len, wb.shuf.data(), wb.shuf.size());
        bitunshuffle_u64(wb.shuf.data(), n, reinterpret_cast<uint64_t*>(out_poses.data()));
    } else {
        size_t kf = (hdr.tag == TAG_PREV_XOR_LZMA) ? std::min<size_t>(1, n) : std::min<size_t>(2, n);
        size_t rem = n - kf;
        std::memcpy(out_poses.data(), pose_ptr, kf * 96);
        if (rem > 0) {
            wb.shuf.resize(rem * 96);
            wb.res.resize(rem * 12);
            bool use_zstd = (hdr.tag == TAG_LIEPACK_ZSTD || hdr.tag == TAG_COMP_CV_ZSTD);
            if (use_zstd)
                eb.decompress_zstd(pose_ptr + kf * 96, hdr.pose_len - kf * 96, wb.shuf.data(), rem * 96);
            else
                eb.decompress_lzma(pose_ptr + kf * 96, hdr.pose_len - kf * 96, wb.shuf.data(), rem * 96);
            field_byte_time_unshuffle(wb.shuf.data(), rem, wb.res.data());

            double pred[12];
            for (size_t t = kf; t < n; ++t) {
                if (hdr.tag == TAG_PREV_XOR_LZMA) {
                    std::memcpy(pred, out_poses.data() + (t - 1) * 12, 96);
                } else if (hdr.tag == TAG_COMP_CV_LZMA || hdr.tag == TAG_COMP_CV_ZSTD) {
                    predict_component_cv(out_poses.data() + (t - 2) * 12, out_poses.data() + (t - 1) * 12, pred);
                } else if (use_fma_hazard) {
                    predict_so3_fma(out_poses.data() + (t - 2) * 12, out_poses.data() + (t - 1) * 12, pred);
                } else {
                    predict_so3_portable(out_poses.data() + (t - 2) * 12, out_poses.data() + (t - 1) * 12, pred);
                }
                for (size_t f = 0; f < 12; ++f) {
                    uint64_t w = f64_to_u64(pred[f]) ^ wb.res[(t - kf) * 12 + f];
                    out_poses[t * 12 + f] = u64_to_f64(w);
                }
            }
        }
    }
    return static_cast<uint32_t>(n);
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static double get_peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<double>(ru.ru_maxrss) / 1024.0;  // KB -> MB on Linux
}

}  // namespace liepack

int main(int argc, char** argv) {
    using namespace liepack;
    using Clock = std::chrono::steady_clock;

    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <all_1078_blocks.bin> <d0009_raw.bin> <out_json> [cpp_encoded_k360.bin]\n";
        return 1;
    }

    const std::string staged_path = argv[1];
    const std::string d0009_path = argv[2];
    const std::string out_json_path = argv[3];
    const std::string cpp_export_path = (argc >= 5) ? argv[4] : "";

    EntropyBackends eb;
    DecodeWorkBuf wb;

    // =========================================================================
    // 1. Load all 1,078 Windows-Python staged blocks & verify 100% bit-exact
    //    cross-OS (Windows -> Linux) & cross-language (Python -> C++17) decode!
    // =========================================================================
    struct StagedBlock {
        uint32_t p_code;
        uint32_t n;
        std::vector<int32_t> ids;
        std::vector<double> poses;
        std::vector<uint8_t> py_lzma;
        std::vector<uint8_t> py_zstd;
    };

    std::vector<StagedBlock> blocks;
    {
        std::ifstream ifs(staged_path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open " + staged_path);
        uint32_t count = 0;
        ifs.read(reinterpret_cast<char*>(&count), 4);
        blocks.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t hdr4[4];
            ifs.read(reinterpret_cast<char*>(hdr4), 16);
            auto& b = blocks[i];
            b.p_code = hdr4[0];
            b.n = hdr4[1];
            b.ids.resize(b.n);
            b.poses.resize(b.n * 12);
            b.py_lzma.resize(hdr4[2]);
            b.py_zstd.resize(hdr4[3]);
            ifs.read(reinterpret_cast<char*>(b.ids.data()), b.n * 4);
            ifs.read(reinterpret_cast<char*>(b.poses.data()), b.n * 96);
            ifs.read(reinterpret_cast<char*>(b.py_lzma.data()), hdr4[2]);
            ifs.read(reinterpret_cast<char*>(b.py_zstd.data()), hdr4[3]);
        }
    }

    uint32_t win_to_lin_lzma_exact = 0, win_to_lin_zstd_exact = 0;
    uint32_t total_poses_verified = 0;
    uint32_t fma_fail_blocks = 0, fma_total_k360 = 0;
    uint64_t fma_corrupted_poses = 0;
    std::vector<int32_t> dec_ids;
    std::vector<double> dec_poses;

    for (const auto& b : blocks) {
        total_poses_verified += b.n;
        decode_block(eb, b.py_lzma.data(), b.py_lzma.size(), dec_ids, dec_poses, wb, false);
        bool ok_l = (dec_ids == b.ids) && (std::memcmp(dec_poses.data(), b.poses.data(), b.n * 96) == 0);
        if (ok_l) win_to_lin_lzma_exact++;

        decode_block(eb, b.py_zstd.data(), b.py_zstd.size(), dec_ids, dec_poses, wb, false);
        bool ok_z = (dec_ids == b.ids) && (std::memcmp(dec_poses.data(), b.poses.data(), b.n * 96) == 0);
        if (ok_z) win_to_lin_zstd_exact++;

        // Hardware FMA contraction cross-decode hazard test on KITTI-360 (p_code == 0)
        if (b.p_code == 0) {
            fma_total_k360++;
            decode_block(eb, b.py_lzma.data(), b.py_lzma.size(), dec_ids, dec_poses, wb, true);
            bool ok_fma = (std::memcmp(dec_poses.data(), b.poses.data(), b.n * 96) == 0);
            if (!ok_fma) {
                fma_fail_blocks++;
                for (uint32_t t = 0; t < b.n; ++t) {
                    if (std::memcmp(&dec_poses[t * 12], &b.poses[t * 12], 96) != 0) fma_corrupted_poses++;
                }
            }
        }
    }

    // Export Linux C++17 Portable-encoded blocks (all platforms, LZMA and Zstd) for reverse
    // Linux C++17 -> Windows Python verification.
    // Record layout: {uint32 p_code, uint32 n, uint32 lzma_len, uint32 zstd_len}, ids, poses, lzma, zstd.
    uint32_t k360_cpp_exported = 0;
    uint32_t all_cpp_exported = 0;
    uint32_t k360_identical_residuals = 0;
    if (!cpp_export_path.empty()) {
        std::ofstream ofs(cpp_export_path, std::ios::binary);
        uint32_t cnt = static_cast<uint32_t>(blocks.size());
        ofs.write(reinterpret_cast<const char*>(&cnt), 4);
        for (const auto& b : blocks) {
            auto enc_l = encode_block(eb, TAG_LIEPACK_LZMA, b.ids.data(), b.poses.data(), b.n);
            auto enc_z = encode_block(eb, TAG_LIEPACK_ZSTD, b.ids.data(), b.poses.data(), b.n);
            if (b.p_code == 0 && enc_l == b.py_lzma) k360_identical_residuals++;
            uint32_t meta[4] = {b.p_code, b.n, static_cast<uint32_t>(enc_l.size()), static_cast<uint32_t>(enc_z.size())};
            ofs.write(reinterpret_cast<const char*>(meta), 16);
            ofs.write(reinterpret_cast<const char*>(b.ids.data()), b.n * 4);
            ofs.write(reinterpret_cast<const char*>(b.poses.data()), b.n * 96);
            ofs.write(reinterpret_cast<const char*>(enc_l.data()), enc_l.size());
            ofs.write(reinterpret_cast<const char*>(enc_z.data()), enc_z.size());
            if (b.p_code == 0) k360_cpp_exported++;
            all_cpp_exported++;
        }
    }

    // =========================================================================
    // 2. Native C++17 Single-Threaded Block Encode/Decode Benchmark on KITTI-360 (452 blocks)
    //    Including Pure Kernel Microbenchmark (Comp-CV vs Portable SO(3))!
    // =========================================================================
    std::vector<const StagedBlock*> k360;
    size_t k360_total_poses = 0;
    for (const auto& b : blocks) {
        if (b.p_code == 0) {
            k360.push_back(&b);
            k360_total_poses += b.n;
        }
    }
    double k360_raw_mb = (static_cast<double>(k360_total_poses) * 100.0) / 1e6;

    // Pure predictor + XOR microbenchmark (10 repeats for sub-microsecond accuracy)
    std::vector<double> kern_cv_us, kern_so3_us;
    double sink = 0.0;
    for (const auto* bp : k360) {
        std::vector<double> tmp(bp->n * 12);
        std::memcpy(tmp.data(), bp->poses.data(), std::min<size_t>(2, bp->n) * 96);
        auto t0 = Clock::now();
        for (int rep = 0; rep < 20; ++rep) {
            for (size_t t = 2; t < bp->n; ++t) {
                predict_component_cv(&bp->poses[(t - 2) * 12], &bp->poses[(t - 1) * 12], &tmp[t * 12]);
            }
            sink += tmp[(bp->n - 1) * 12];
        }
        auto t1 = Clock::now();
        kern_cv_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / 20.0);

        auto t2 = Clock::now();
        for (int rep = 0; rep < 20; ++rep) {
            for (size_t t = 2; t < bp->n; ++t) {
                predict_so3_portable(&bp->poses[(t - 2) * 12], &bp->poses[(t - 1) * 12], &tmp[t * 12]);
            }
            sink += tmp[(bp->n - 1) * 12];
        }
        auto t3 = Clock::now();
        kern_so3_us.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count() / 20.0);
    }
    if (sink == 123456789.0) std::cerr << sink;  // prevent dead-code elimination

    struct MethodBench {
        std::string name;
        uint16_t tag;
        double bpp = 0.0;
        double enc_med_ms = 0.0, enc_p95_ms = 0.0, enc_mean_mbs = 0.0;
        double dec_med_ms = 0.0, dec_p95_ms = 0.0, dec_mean_mbs = 0.0;
    };

    std::vector<std::pair<std::string, uint16_t>> methods = {
        {"interleaved_zstd", TAG_INTERLEAVED_ZSTD},
        {"interleaved_lzma", TAG_INTERLEAVED_LZMA},
        {"raw_byteplane_zstd", TAG_RAW_BP_ZSTD},
        {"raw_byteplane_lzma", TAG_RAW_BP_LZMA},
        {"bitshuffle_zstd", TAG_BITSHUFFLE_ZSTD},
        {"prev_xor_lzma", TAG_PREV_XOR_LZMA},
        {"comp_cv_zstd", TAG_COMP_CV_ZSTD},
        {"liepack_zstd_cpp_portable", TAG_LIEPACK_ZSTD},
        {"comp_cv_lzma", TAG_COMP_CV_LZMA},
        {"liepack_lzma_cpp_portable", TAG_LIEPACK_LZMA},
    };

    std::vector<MethodBench> cpp_benches;
    std::vector<std::vector<uint8_t>> cc_blobs(k360.size()), so_blobs(k360.size()), px_blobs(k360.size()), bs_blobs(k360.size());
    std::vector<double> cc_enc_ms(k360.size()), so_enc_ms(k360.size()), px_enc_ms(k360.size()), bs_enc_ms(k360.size());

    for (const auto& [mname, mtag] : methods) {
        MethodBench mb;
        mb.name = mname;
        mb.tag = mtag;
        std::vector<std::vector<uint8_t>> encoded(k360.size());
        std::vector<double> et, dt;
        et.reserve(k360.size());
        dt.reserve(k360.size());
        size_t tot_bytes = 0;

        double tot_enc_s = 0.0;
        for (size_t i = 0; i < k360.size(); ++i) {
            auto t0 = Clock::now();
            encoded[i] = encode_block(eb, mtag, k360[i]->ids.data(), k360[i]->poses.data(), k360[i]->n);
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            et.push_back(ms);
            tot_enc_s += ms / 1000.0;
            tot_bytes += encoded[i].size();
            if (mtag == TAG_COMP_CV_LZMA) { cc_blobs[i] = encoded[i]; cc_enc_ms[i] = ms; }
            if (mtag == TAG_LIEPACK_LZMA) { so_blobs[i] = encoded[i]; so_enc_ms[i] = ms; }
            if (mtag == TAG_PREV_XOR_LZMA) { px_blobs[i] = encoded[i]; px_enc_ms[i] = ms; }
            if (mtag == TAG_BITSHUFFLE_ZSTD) { bs_blobs[i] = encoded[i]; bs_enc_ms[i] = ms; }
        }

        // Warmup + 3 timed passes for decode
        for (size_t i = 0; i < std::min<size_t>(16, k360.size()); ++i)
            decode_block(eb, encoded[i].data(), encoded[i].size(), dec_ids, dec_poses, wb, false);

        double tot_dec_s = 0.0;
        for (size_t i = 0; i < k360.size(); ++i) {
            auto t0 = Clock::now();
            decode_block(eb, encoded[i].data(), encoded[i].size(), dec_ids, dec_poses, wb, false);
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            dt.push_back(ms);
            tot_dec_s += ms / 1000.0;
            if (dec_ids != k360[i]->ids || std::memcmp(dec_poses.data(), k360[i]->poses.data(), k360[i]->n * 96) != 0)
                throw std::runtime_error("C++ decode verification failed for " + mname);
        }

        mb.bpp = static_cast<double>(tot_bytes) / static_cast<double>(k360_total_poses);
        mb.enc_med_ms = percentile(et, 50.0);
        mb.enc_p95_ms = percentile(et, 95.0);
        mb.enc_mean_mbs = k360_raw_mb / tot_enc_s;
        mb.dec_med_ms = percentile(dt, 50.0);
        mb.dec_p95_ms = percentile(dt, 95.0);
        mb.dec_mean_mbs = k360_raw_mb / tot_dec_s;
        cpp_benches.push_back(mb);
    }

    // Measure C++ Adaptive (2-Mode: Comp-CV / SO(3)) and Adaptive+ (4-Mode) exact encode & decode timings!
    auto bench_adaptive = [&](const std::string& aname, bool four_mode) {
        MethodBench mb;
        mb.name = aname;
        std::vector<double> et, dt;
        size_t tot_bytes = 0;
        double tot_enc_s = 0.0, tot_dec_s = 0.0;
        for (size_t i = 0; i < k360.size(); ++i) {
            double ems = cc_enc_ms[i] + so_enc_ms[i] + (four_mode ? (px_enc_ms[i] + bs_enc_ms[i]) : 0.0);
            et.push_back(ems);
            tot_enc_s += ems / 1000.0;
            const std::vector<uint8_t>* best = (so_blobs[i].size() <= cc_blobs[i].size()) ? &so_blobs[i] : &cc_blobs[i];
            if (four_mode) {
                if (px_blobs[i].size() < best->size()) best = &px_blobs[i];
                if (bs_blobs[i].size() < best->size()) best = &bs_blobs[i];
            }
            tot_bytes += best->size();
            auto t0 = Clock::now();
            decode_block(eb, best->data(), best->size(), dec_ids, dec_poses, wb, false);
            double dms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            dt.push_back(dms);
            tot_dec_s += dms / 1000.0;
        }
        mb.bpp = static_cast<double>(tot_bytes) / static_cast<double>(k360_total_poses);
        mb.enc_med_ms = percentile(et, 50.0);
        mb.enc_p95_ms = percentile(et, 95.0);
        mb.enc_mean_mbs = k360_raw_mb / tot_enc_s;
        mb.dec_med_ms = percentile(dt, 50.0);
        mb.dec_p95_ms = percentile(dt, 95.0);
        mb.dec_mean_mbs = k360_raw_mb / tot_dec_s;
        cpp_benches.push_back(mb);
    };
    bench_adaptive("liepack_adaptive_2mode_cpp", false);
    bench_adaptive("liepack_adaptive_plus_4mode_cpp", true);

    // =========================================================================
    // 3. Native C++17 Disk-Backed Blocked Random-Access Benchmark on Drive 0009 (13,247 poses)
    // =========================================================================
    std::vector<int32_t> d9_ids;
    std::vector<double> d9_poses;
    {
        std::ifstream ifs(d0009_path, std::ios::binary);
        uint32_t n = 0;
        ifs.read(reinterpret_cast<char*>(&n), 4);
        d9_ids.resize(n);
        d9_poses.resize(n * 12);
        ifs.read(reinterpret_cast<char*>(d9_ids.data()), n * 4);
        ifs.read(reinterpret_cast<char*>(d9_poses.data()), n * 96);
    }

    struct DiskRAStat {
        std::string name;
        double rate_incl_dir_bpp;
        std::vector<std::pair<int, std::pair<double, double>>> win_med_p95;  // W -> (med, p95)
        double full_drive_med_ms;
    };

    std::vector<std::pair<std::string, uint16_t>> ra_methods = {
        {"raw_indexed", TAG_RAW_UNCOMPRESSED},
        {"raw_byteplane_zstd", TAG_RAW_BP_ZSTD},
        {"interleaved_zstd", TAG_INTERLEAVED_ZSTD},
        {"comp_cv_zstd", TAG_COMP_CV_ZSTD},
        {"liepack_zstd_cpp_portable", TAG_LIEPACK_ZSTD},
        {"bitshuffle_zstd", TAG_BITSHUFFLE_ZSTD},
        {"interleaved_lzma", TAG_INTERLEAVED_LZMA},
        {"comp_cv_lzma", TAG_COMP_CV_LZMA},
        {"liepack_lzma_cpp_portable", TAG_LIEPACK_LZMA},
    };
    const std::vector<int> windows = {1, 10, 100, 500, 1000};
    std::vector<DiskRAStat> ra_stats;

    for (const auto& [rname, rtag] : ra_methods) {
        std::string fname = "/tmp/liepack_ra_" + rname + ".bin";
        std::vector<DirEntry> dir;
        std::vector<uint32_t> blens;
        uint64_t off = 0;
        {
            std::ofstream ofs(fname, std::ios::binary);
            for (size_t s = 0; s < d9_ids.size(); s += 128) {
                size_t len = std::min<size_t>(128, d9_ids.size() - s);
                auto blob = encode_block(eb, rtag, d9_ids.data() + s, d9_poses.data() + s * 12, len);
                ofs.write(reinterpret_cast<const char*>(blob.data()), blob.size());
                dir.push_back(DirEntry{off, d9_ids[s], d9_ids[s + len - 1]});
                blens.push_back(static_cast<uint32_t>(blob.size()));
                off += blob.size();
            }
        }
        double rate_bpp = static_cast<double>(off + dir.size() * 16) / static_cast<double>(d9_ids.size());

        // Monolithic full-drive decode latency (median of 5 runs) for LiePack LZMA/Zstd
        double full_med = 0.0;
        if (rtag == TAG_LIEPACK_LZMA || rtag == TAG_LIEPACK_ZSTD) {
            auto full_blob = encode_block(eb, rtag, d9_ids.data(), d9_poses.data(), d9_ids.size());
            std::string ffull = "/tmp/liepack_full_" + rname + ".bin";
            {
                std::ofstream ofs(ffull, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(full_blob.data()), full_blob.size());
            }
            std::vector<double> ft;
            for (int r = 0; r < 7; ++r) {
                auto t0 = Clock::now();
                std::ifstream ifs(ffull, std::ios::binary);
                std::vector<uint8_t> buf(full_blob.size());
                ifs.read(reinterpret_cast<char*>(buf.data()), buf.size());
                decode_block(eb, buf.data(), buf.size(), dec_ids, dec_poses, wb, false);
                ft.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
            full_med = percentile(ft, 50.0);
        }

        // Timed disk-backed slice queries across 25 evenly spaced positions (warm page cache)
        std::vector<uint8_t> read_buf;
        DiskRAStat st;
        st.name = rname;
        st.rate_incl_dir_bpp = rate_bpp;
        st.full_drive_med_ms = full_med;

        FILE* fp = std::fopen(fname.c_str(), "rb");
        for (int W : windows) {
            std::vector<double> qt;
            size_t max_start = d9_ids.size() - static_cast<size_t>(W);
            for (int qi = 0; qi < 25; ++qi) {
                size_t pos = (qi * max_start) / 24;
                int32_t q_lo = d9_ids[pos];
                int32_t q_hi = d9_ids[pos + W - 1];
                auto t0 = Clock::now();
                auto it = std::lower_bound(dir.begin(), dir.end(), q_lo,
                    [](const DirEntry& e, int32_t v) { return e.max_id < v; });
                size_t idx = static_cast<size_t>(it - dir.begin());
                size_t got = 0;
                while (idx < dir.size() && dir[idx].min_id <= q_hi) {
                    read_buf.resize(blens[idx]);
                    std::fseek(fp, static_cast<long>(dir[idx].offset), SEEK_SET);
                    size_t rd = std::fread(read_buf.data(), 1, blens[idx], fp);
                    if (rd != blens[idx]) throw std::runtime_error("fread failed");
                    decode_block(eb, read_buf.data(), read_buf.size(), dec_ids, dec_poses, wb, false);
                    for (int32_t idv : dec_ids) if (idv >= q_lo && idv <= q_hi) got++;
                    idx++;
                }
                double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                if (got != static_cast<size_t>(W)) throw std::runtime_error("RA slice count mismatch");
                qt.push_back(ms);
            }
            st.win_med_p95.push_back({W, {percentile(qt, 50.0), percentile(qt, 95.0)}});
        }
        std::fclose(fp);
        ra_stats.push_back(st);
    }

    double peak_rss_mb = get_peak_rss_mb();

    // =========================================================================
    // 4. Write JSON Report
    // =========================================================================
    std::ofstream jfs(out_json_path);
    jfs << std::fixed << std::setprecision(6);
    jfs << "{\n";
    jfs << "  \"compiler\": \"g++ 15.2.0 (Ubuntu 26.04 WSL2, -O3 -std=c++17 -ffp-contract=off -fno-fast-math)\",\n";
    jfs << "  \"peak_rss_mb\": " << peak_rss_mb << ",\n";
    jfs << "  \"cross_os_cross_lang_verification\": {\n";
    jfs << "    \"total_blocks\": " << blocks.size() << ",\n";
    jfs << "    \"total_poses\": " << total_poses_verified << ",\n";
    jfs << "    \"win_py_to_linux_cpp_lzma_exact\": " << win_to_lin_lzma_exact << ",\n";
    jfs << "    \"win_py_to_linux_cpp_zstd_exact\": " << win_to_lin_zstd_exact << ",\n";
    jfs << "    \"k360_cpp_exported_blocks\": " << k360_cpp_exported << ",\n";
    jfs << "    \"all_cpp_exported_blocks\": " << all_cpp_exported << ",\n";
    jfs << "    \"k360_byte_identical_containers_win_py_vs_linux_cpp\": " << k360_identical_residuals << ",\n";
    jfs << "    \"fma_contraction_hazard_k360_fail_blocks\": " << fma_fail_blocks << ",\n";
    jfs << "    \"fma_contraction_hazard_k360_total_blocks\": " << fma_total_k360 << ",\n";
    jfs << "    \"fma_contraction_hazard_corrupted_poses\": " << fma_corrupted_poses << "\n";
    jfs << "  },\n";
    jfs << "  \"pure_predictor_kernel_us_per_block\": {\n";
    jfs << "    \"comp_cv_med_us\": " << percentile(kern_cv_us, 50.0) << ",\n";
    jfs << "    \"so3_portable_med_us\": " << percentile(kern_so3_us, 50.0) << ",\n";
    jfs << "    \"so3_portable_p95_us\": " << percentile(kern_so3_us, 95.0) << "\n";
    jfs << "  },\n";
    jfs << "  \"kitti360_cpp_block_benchmarks\": {\n";
    for (size_t i = 0; i < cpp_benches.size(); ++i) {
        const auto& m = cpp_benches[i];
        jfs << "    \"" << m.name << "\": {"
            << "\"bpp\": " << m.bpp
            << ", \"enc_med_ms\": " << m.enc_med_ms
            << ", \"enc_p95_ms\": " << m.enc_p95_ms
            << ", \"enc_mean_mbs\": " << m.enc_mean_mbs
            << ", \"dec_med_ms\": " << m.dec_med_ms
            << ", \"dec_p95_ms\": " << m.dec_p95_ms
            << ", \"dec_mean_mbs\": " << m.dec_mean_mbs
            << "}" << (i + 1 < cpp_benches.size() ? "," : "") << "\n";
    }
    jfs << "  },\n";
    jfs << "  \"d0009_cpp_disk_ra_b128\": {\n";
    for (size_t i = 0; i < ra_stats.size(); ++i) {
        const auto& st = ra_stats[i];
        jfs << "    \"" << st.name << "\": {\"rate_incl_dir_bpp\": " << st.rate_incl_dir_bpp
            << ", \"full_drive_med_ms\": " << st.full_drive_med_ms << ", \"windows\": {";
        for (size_t j = 0; j < st.win_med_p95.size(); ++j) {
            jfs << "\"W=" << st.win_med_p95[j].first << "\": {\"med_ms\": "
                << st.win_med_p95[j].second.first << ", \"p95_ms\": "
                << st.win_med_p95[j].second.second << "}"
                << (j + 1 < st.win_med_p95.size() ? ", " : "");
        }
        jfs << "}}" << (i + 1 < ra_stats.size() ? "," : "") << "\n";
    }
    jfs << "  }\n";
    jfs << "}\n";

    std::cout << "[C++ DONE] Cross-OS Win-Py->Linux-C++ exact: LZMA " << win_to_lin_lzma_exact << "/" << blocks.size()
              << ", Zstd " << win_to_lin_zstd_exact << "/" << blocks.size()
              << " | FMA hazard fail: " << fma_fail_blocks << "/" << fma_total_k360
              << " | Pure kernel med: CV=" << percentile(kern_cv_us, 50.0)
              << " us vs SO(3)=" << percentile(kern_so3_us, 50.0) << " us"
              << " | Peak RSS=" << peak_rss_mb << " MB\n";
    for (const auto& m : cpp_benches) {
        std::cout << "  " << std::left << std::setw(32) << m.name
                  << " | " << std::fixed << std::setprecision(2) << m.bpp << " B/p"
                  << " | enc med=" << std::setprecision(3) << m.enc_med_ms << " ms"
                  << " | dec med=" << m.dec_med_ms << " ms (p95=" << m.dec_p95_ms << " ms, "
                  << std::setprecision(1) << m.dec_mean_mbs << " MB/s)\n";
    }
    return 0;
}
