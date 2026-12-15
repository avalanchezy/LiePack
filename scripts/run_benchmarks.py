"""Reproducible benchmark driver for LiePack across KITTI-360, Newer College, and EuRoC MAV.

Usage:
    python scripts/run_benchmarks.py --dataset kitti360 --input path/to/poses.txt
    python scripts/run_benchmarks.py --dataset euroc --input path/to/MH_01_easy.csv --stride 10
    python scripts/run_benchmarks.py --dataset newer_college --input path/to/registered_poses.csv
    python scripts/run_benchmarks.py --self-test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from liepack import (
    INTERLEAVED,
    LIEPACK_LZMA,
    LIEPACK_ZSTD,
    MATCHED_COMPONENT,
    PREVIOUS_XOR,
    RAW_BYTEPLANE,
    decode,
    decode_portable_reference,
    encode,
    encode_archive,
    encode_portable_candidate,
    load_pose_file,
    partition_pose_blocks,
    query_time_range,
)

# Official ETH Zurich ASL EuRoC MAV cam0 boresight/lever-arm extrinsic T_imu_cam
EUROC_T_BC = np.array([
    [ 0.0148655429818, -0.999880929698,   0.00414029679422, -0.0216401454975 ],
    [ 0.999557249008,   0.0149672133247,  0.025715529948,   -0.064676986768  ],
    [-0.0257744366974,  0.00375618835797, 0.999660727178,    0.00981073058949],
    [ 0.0,              0.0,              0.0,               1.0             ],
], dtype="<f8")


def load_euroc_cam0(fp: Path, stride: int = 10) -> tuple[np.ndarray, np.ndarray]:
    arr = np.loadtxt(fp, delimiter=",", comments="#", usecols=(0, 1, 2, 3, 4, 5, 6, 7))[::stride]
    T_wb = np.zeros((len(arr), 4, 4), dtype="<f8")
    T_wb[:, :3, :3] = Rotation.from_quat(arr[:, [5, 6, 7, 4]]).as_matrix()
    T_wb[:, :3, 3] = arr[:, 1:4]
    T_wb[:, 3, 3] = 1.0
    T_wc = np.einsum("nij,jk->nik", T_wb, EUROC_T_BC)
    return np.arange(len(arr), dtype="<i4"), np.ascontiguousarray(T_wc[:, :3, :], dtype="<f8")


def load_newer_college(fp: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(fp, "r", encoding="utf-8") as fh:
        _ = fh.readline()
        first = fh.readline().strip()
    if "," in first:
        arr = np.loadtxt(fp, delimiter=",", skiprows=1)
        ts = arr[:, 0].astype(np.int64) * 1_000_000_000 + arr[:, 1].astype(np.int64)
        pos, quat = arr[:, 2:5], arr[:, 5:9]
    else:
        arr = np.loadtxt(fp, skiprows=1)
        ts = np.round(arr[:, 0] * 1e9).astype(np.int64)
        pos, quat = arr[:, 1:4], arr[:, 4:8]
    keep = np.concatenate([[True], np.diff(ts) > 0])
    pos, quat = pos[keep], quat[keep]
    poses = np.empty((len(pos), 3, 4), dtype="<f8")
    poses[:, :, :3] = Rotation.from_quat(quat).as_matrix()
    poses[:, :, 3] = pos
    return np.arange(len(pos), dtype="<i4"), np.ascontiguousarray(poses, dtype="<f8")


def run_benchmark(ids: np.ndarray, poses: np.ndarray, block_size: int = 128) -> None:
    blks = partition_pose_blocks(ids, poses, block_size=block_size)
    raw_bytes = len(ids) * 100
    methods = [
        ("Interleaved LZMA-6", INTERLEAVED, False),
        ("Raw Byteplane + LZMA-6", RAW_BYTEPLANE, False),
        ("Prev-Pose XOR + LZMA-6", PREVIOUS_XOR, False),
        ("Component-CV + LZMA-6", MATCHED_COMPONENT, False),
        ("LiePack-Zstd (Interactive)", LIEPACK_ZSTD, False),
        ("LiePack-LZMA (Host-BLAS)", LIEPACK_LZMA, False),
        ("LiePack-LZMA (Portable)", LIEPACK_LZMA, True),
    ]
    print(f"Poses: {len(ids):,} | Blocks (B={block_size}): {len(blks)} | Raw: {raw_bytes:,} B")
    for label, method, portable in methods:
        tot = 0
        t_dec = []
        for bi, bp in blks:
            stream = encode_portable_candidate(bi, bp) if (method == LIEPACK_LZMA and portable) else encode(method, bi, bp, portable=portable)
            tot += len(stream)
            t0 = time.perf_counter()
            _, di, dp = decode(stream)
            t_dec.append((time.perf_counter() - t0) * 1000.0)
            assert np.array_equal(di, bi) and np.array_equal(dp.view("<u8"), bp.view("<u8"))
            if method == LIEPACK_LZMA and portable:
                _, ri, rp = decode_portable_reference(stream)
                assert np.array_equal(ri, bi) and np.array_equal(rp.view("<u8"), bp.view("<u8"))
        bpp = tot / len(ids)
        vs_raw = (1.0 - tot / raw_bytes) * 100.0
        print(f"  {label:28s}: {tot:10,d} B | {bpp:6.2f} B/pose | -{vs_raw:5.2f}% vs Raw | dec med={np.median(t_dec):.3f} ms | exact={len(blks)}/{len(blks)}")

    # Verify random-access directory slice query
    directory = encode_archive(ids, poses, block_size=block_size, method=LIEPACK_LZMA, portable=True)
    mid = len(ids) // 2
    q_lo, q_hi = int(ids[mid]), int(ids[min(len(ids) - 1, mid + 99)])
    q_ids, q_poses = query_time_range(directory, q_lo, q_hi)
    mask = (ids >= q_lo) & (ids <= q_hi)
    assert np.array_equal(q_ids, ids[mask]) and np.array_equal(q_poses.view("<u8"), poses[mask].view("<u8"))
    print(f"  Random-access 100-pose slice [{q_lo}, {q_hi}] verified bit-exact ({len(q_ids)} poses).")


def self_test() -> None:
    rng = np.random.default_rng(2026)
    n = 512
    angles = np.cumsum(0.03 + 0.002 * rng.standard_normal((n, 3)), axis=0)
    poses = np.empty((n, 3, 4), dtype="<f8")
    poses[:, :, :3] = Rotation.from_rotvec(angles).as_matrix()
    poses[:, :, 3] = np.cumsum(0.4 + 0.01 * rng.standard_normal((n, 3)), axis=0)
    ids = np.arange(n, dtype="<i4")
    print("Running synthetic 6-DoF helical trajectory self-test...")
    run_benchmark(ids, poses, block_size=128)


def main() -> None:
    ap = argparse.ArgumentParser(description="LiePack lossless 6-DoF trajectory codec benchmark")
    ap.add_argument("--dataset", choices=["kitti360", "euroc", "newer_college"])
    ap.add_argument("--input", type=Path)
    ap.add_argument("--stride", type=int, default=10, help="EuRoC subsampling stride (10=20Hz, 20=10Hz)")
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test or not args.input:
        self_test()
        return

    if args.dataset == "kitti360":
        ids, poses = load_pose_file(args.input)
    elif args.dataset == "euroc":
        ids, poses = load_euroc_cam0(args.input, stride=args.stride)
    else:
        ids, poses = load_newer_college(args.input)
    run_benchmark(ids, poses, block_size=args.block_size)


if __name__ == "__main__":
    main()
