# LiePack

**Bit-Exact Block-Indexed Compression of 6-DoF Georeferencing Trajectories for Mobile Mapping Systems**

Reference Python and standalone native **C++17** implementations (`-ffp-contract=off`), independent scalar IEEE-754 `binary64` reference decoder, lossless floating-point codec comparators (Gorilla, ALP-RD, FPC, Chimp128, HDF5 byte-shuffle, Bitshuffle), and multi-platform reproducible benchmark suite accompanying our *Sensors* manuscript (Yuexia Qian, Weijie Gu and Yi Zhu).

## Overview

Mobile mapping systems (MMS) across vehicular, handheld LiDAR-SLAM, and airborne UAV platforms archive high-frequency 6-DoF exterior-orientation trajectories as 32-bit frame identifiers paired with $3 \times 4$ IEEE-754 `binary64` rigid transformation matrices $[\mathbf{R}_t \mid \mathbf{p}_t]$ ($100.0\text{ B/pose}$ raw). **LiePack** provides a portable, bit-exact, block-indexed archival container framework with geometry-aware prediction:

- **Self-Contained Block Containers ($B = 128$):** Fixed 24-byte header (`LIEPACK\0`), Zstandard-9 delta frame-ID stream, verbatim `binary64` keyframes, and a 16-B/block session directory `[offset, min_id, max_id]` for $O(\log M)$ random-access slice queries.
- **Dual-Path $\mathrm{SE}(3)$ Predictive Coding & Multi-Regime Adaptive+ Mode:** Causal $\mathrm{SO}(3)$ right-group rotation composition $\widehat{\mathbf{R}}_t = \mathbf{R}_{t-1}(\mathbf{R}_{t-2}^\top \mathbf{R}_{t-1})$ paired with constant-velocity translation extrapolation $\widehat{\mathbf{p}}_t = 2\mathbf{p}_{t-1} - \mathbf{p}_{t-2}$, plus zero-additional-header-byte multi-regime per-block adaptation (**LiePack-Adaptive+**) selecting among $\mathrm{SO}(3)$+LZMA, Comp-CV+LZMA, Prev-XOR+LZMA, and Bitshuffle+Zstd via the existing 16-bit codec tag.
- **Normative Portable IEEE-754 Binary64 Contract (Profile 2):** Explicit non-contracted three-term dot-product order eliminating cross-platform BLAS/FMA rounding drift, verified **bidirectionally across Windows 11 Python and compiled Linux C++17 (`g++ -O3 -ffp-contract=off`)** on all 1,078/1,078 blocks (136,320 poses).
- **Native C++17 Performance:** Pure Portable $\mathrm{SO}(3)$ kernel executes in **1.10 µs per 128-pose block** (8.7 ns/pose), achieving **0.009 ms/block (1.28 GB/s)** for LiePack-Zstd and **0.213 ms/block (57.4 MB/s)** for LiePack-LZMA (within 1.4% of Component-CV+LZMA).

## Multi-Platform Benchmark Summary ($B = 128$, Release `v1.0`)

| Format ($B = 128$, excl. $+0.126\text{ B/p}$ dir.) | KITTI-360 (Vehicular, 8 drives) | EuRoC MAV (UAV 20 Hz, 11 flights) | Newer College (Handheld 10 Hz, 5 surveys) | C++17 Dec. Med (KITTI-360) |
| :--- | :---: | :---: | :---: | :---: |
| Raw `binary64` + `int32` ID | 100.00 B/p | 100.00 B/p | 100.00 B/p | — |
| Interleaved LZMA-6 | 81.48 B/p | 84.88 B/p | 84.57 B/p | 0.249 ms (50.6 MB/s) |
| Gorilla (VLDB '15) | 83.00 B/p | 84.18 B/p | 84.45 B/p | — |
| HDF5 Byte-Shuffle + Zstd-9 | 81.72 B/p | 81.32 B/p | 84.03 B/p | — |
| ALP-RD (SIGMOD '24) | 79.98 B/p | 81.00 B/p | 80.58 B/p | — |
| FPC (IEEE TC '09) | 79.92 B/p | 82.40 B/p | 84.88 B/p | — |
| Chimp128 (VLDB '22) | 77.55 B/p | 79.08 B/p | 80.48 B/p | — |
| Bitshuffle + Zstd-9 | 76.27 B/p | 78.54 B/p | 78.52 B/p | 0.288 ms (43.6 MB/s) |
| Component-CV + Byteplane + LZMA-6 | 73.40 B/p | 75.51 B/p | 80.09 B/p | 0.210 ms (60.3 MB/s) |
| **LiePack-Zstd (Portable)** | 74.13 B/p (−25.87%) | 75.93 B/p (−24.07%) | 80.52 B/p (−19.48%) | **0.009 ms (1,276 MB/s)** |
| **LiePack-LZMA (Portable)** | 73.25 B/p (−26.75%) | 75.42 B/p (−24.58%) | 79.93 B/p (−20.07%) | **0.213 ms (57.4 MB/s)** |
| **LiePack-Adaptive+ (4-Mode, 0 header B)** | **73.24 B/p** (−26.76%) | **75.36 B/p** (−24.64%) | **78.44 B/p** (−21.56%) | **0.202 ms (62.3 MB/s)** |

- **Bit-exactness:** 1,078 / 1,078 blocks verified bit-exact bidirectionally between Windows Python and Linux C++17 (`-ffp-contract=off`).
- **Fixed 6.4 s UAV window control (200 Hz):** 65.88 B/p (−34.12% vs. raw), with $\mathrm{SO}(3)$ gain scaling 6.2× from 200 Hz to 5 Hz.
- **Native C++17 disk-backed random access (Drive 0009, 100-pose slice):** 0.020 ms Zstd (**101.8×** vs. 1.99 ms full-drive) and 0.426 ms LZMA (**46.0×** vs. 19.58 ms full-drive), within 2–3 µs of Component-CV.
- **Synthetic Velodyne HDL-64E re-projection along real KITTI-360 Drive 0009 (100 scans, 6.55M rays):** 100.000% bit-identical 3D coordinates (0.000000 m RMSE), **4.4×** end-to-end speedup.

## Installation & Quick Start

### Python Reference Implementation
```bash
pip install -r requirements.txt
python scripts/run_benchmarks.py --self-test
```

### Standalone Native C++17 Portable Implementation (Linux)
```bash
g++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -Wall -Wextra \
    cpp/liepack_portable.cpp -ldl -o liepack_portable
```

## Repository Structure

```text
LiePack/
├── liepack/
│   ├── __init__.py                             # Public API exports
│   └── codec.py                                # Host-BLAS & Portable IEEE-754 encoder/decoder, reference decoder & BlockDirectory
├── cpp/
│   └── liepack_portable.cpp                    # Zero-dependency native C++17 Portable IEEE-754 codec & disk-RA benchmark
├── scripts/
│   ├── run_benchmarks.py                       # Standalone multi-platform benchmark & self-test CLI
│   ├── run_sota_and_ablation_suite.py          # Lossless codec comparators, blocked RA & LiDAR re-projection suite
│   ├── run_extended_benchmarks.py              # ALP-RD, HDF5 shuffle, Adaptive+, EuRoC rate sweep, XOR bridge, C++17 block export
│   ├── run_reprojection_timing.py              # Per-mode retrieval / pure re-projection / end-to-end timing (LiDAR case study)
│   └── verify_cpp_to_python.py                 # Reverse check: decode C++17-encoded blocks in Python (production + reference decoders)
├── results/
│   ├── multi_platform_summary.json             # Cross-platform summary statistics
│   ├── multi_platform_benchmark_results.json   # Complete multi-platform & reference-codec benchmark JSON
│   ├── extended_benchmarks_results.json        # ALP-RD, HDF5-shuffle, Adaptive+, unified EuRoC & XOR bridge JSON
│   ├── cpp_benchmark_results.json              # Native C++17 (-ffp-contract=off) cross-OS & disk-RA benchmark JSON
│   ├── cpp_to_python_verification.json         # Linux C++17 -> Windows Python decode of all 1,078 blocks (LZMA + Zstd)
│   └── reprojection_timing.json                # Per-mode LiDAR re-projection timing (medians of 30 runs)
├── requirements.txt
├── LICENSE                                     # MIT License
└── README.md
```

## License

Released under the [MIT License](LICENSE).
