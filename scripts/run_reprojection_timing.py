"""Per-mode end-to-end timing for the 100-scan LiDAR re-projection case study.

Same setup as module [9/9] of run_sota_and_ablation_suite.py (KITTI-360 Drive 0009,
scans 4200-4299, synthetic Velodyne HDL-64E 64x1024 scan, seed 2026), but each mode is
timed separately: pose retrieval, pure re-projection of the retrieved poses (no ground-truth
projection, no comparison), and the full retrieve+project pipeline measured as one interval.
All figures are medians over --repeats runs.
"""
from __future__ import annotations

import argparse
import bisect
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))
from liepack import codec as lp  # noqa: E402

DRIVE = "2013_05_28_drive_0009_sync"


def make_scan() -> np.ndarray:
    rng = np.random.default_rng(2026)
    elev = np.deg2rad(np.linspace(-24.8, 2.0, 64))
    azim = np.linspace(0.0, 2.0 * np.pi, 1024, endpoint=False)
    el_g, az_g = np.meshgrid(elev, azim, indexing="ij")
    ranges = rng.uniform(5.0, 100.0, size=el_g.shape)
    return np.column_stack([
        (ranges * np.cos(el_g) * np.cos(az_g)).ravel(),
        (ranges * np.cos(el_g) * np.sin(az_g)).ravel(),
        (ranges * np.sin(el_g)).ravel(),
    ]).astype(np.float64)


def project(scan: np.ndarray, poses: np.ndarray) -> list[np.ndarray]:
    return [scan @ p[:, :3].T + p[:, 3] for p in poses]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti360-dir", type=Path, default=REPO_DIR / "data" / "kitti360")
    ap.add_argument("--out", type=Path, default=REPO_DIR / "results" / "reprojection_timing.json")
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()

    pose_file = next((args.kitti360_dir / "final").rglob(f"{DRIVE}/poses.txt"), None)
    block_dir = args.kitti360_dir / "final" / DRIVE
    if pose_file is not None:
        ids, poses = lp.load_pose_file(pose_file)
    elif (args.kitti360_dir / "final" / f"{DRIVE}.txt").exists():
        ids, poses = lp.load_pose_file(args.kitti360_dir / "final" / f"{DRIVE}.txt")
    else:  # directory of LiePack block files (block_0000.mbp, ...)
        dec = []
        for f in sorted(block_dir.glob("block_*.mbp")):
            raw = f.read_bytes()
            if raw[:8] == b"MBPOSE1\0":  # legacy magic of the archived audit blocks
                raw = lp.MAGIC + raw[8:]
            dec.append(lp.decode(raw))
        ids = np.concatenate([d[1] for d in dec])
        poses = np.concatenate([d[2] for d in dec])

    scan = make_scan()
    win_start, win_len = 4200, 100
    gt_ids = ids[win_start:win_start + win_len]
    gt_poses = poses[win_start:win_start + win_len]
    q_lo, q_hi = int(gt_ids[0]), int(gt_ids[-1])
    gt_world = project(scan, gt_poses)

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        f_full = tmp / "full.mbp"
        f_full.write_bytes(lp.encode(lp.LIEPACK_LZMA, ids, poses, portable=True))
        archives = {}
        for name, tag in [("lzma", lp.LIEPACK_LZMA), ("zstd", lp.LIEPACK_ZSTD)]:
            fpath, directory, off = tmp / f"b128_{name}.mbp", [], 0
            with open(fpath, "wb") as fh:
                for s in range(0, len(ids), 128):
                    b = lp.encode(tag, ids[s:s + 128], poses[s:s + 128], portable=True)
                    fh.write(b)
                    directory.append((off, len(b), int(ids[s]), int(ids[min(s + 128, len(ids)) - 1])))
                    off += len(b)
            archives[name] = (fpath, directory)

        def retrieve_full() -> np.ndarray:
            _, fid, fpos = lp.decode(f_full.read_bytes())
            return fpos[(fid >= q_lo) & (fid <= q_hi)]

        def make_ra(fpath: Path, directory: list):
            max_ids = [d[3] for d in directory]
            min_ids = [d[2] for d in directory]

            def retrieve() -> np.ndarray:
                idx = bisect.bisect_left(max_ids, q_lo)
                parts = []
                with open(fpath, "rb") as fp:
                    while idx < len(directory) and min_ids[idx] <= q_hi:
                        off_b, len_b, _, _ = directory[idx]
                        fp.seek(off_b)
                        _, rid, rpos = lp.decode(fp.read(len_b))
                        parts.append(rpos[(rid >= q_lo) & (rid <= q_hi)])
                        idx += 1
                return np.concatenate(parts, axis=0)
            return retrieve

        modes = {
            "full_drive_lzma_portable": retrieve_full,
            "b128_liepack_lzma_portable": make_ra(*archives["lzma"]),
            "b128_liepack_zstd_portable": make_ra(*archives["zstd"]),
        }

        res, lossy = {}, {}
        for name, retrieve in modes.items():
            got = retrieve()
            world = project(scan, got)
            exact = all(np.array_equal(a.view("<u8"), b.view("<u8")) for a, b in zip(world, gt_world))
            t_ret, t_proj, t_e2e = [], [], []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                got = retrieve()
                t1 = time.perf_counter()
                _ = project(scan, got)
                t2 = time.perf_counter()
                t_ret.append((t1 - t0) * 1e3)
                t_proj.append((t2 - t1) * 1e3)
                t0 = time.perf_counter()
                _ = project(scan, retrieve())
                t_e2e.append((time.perf_counter() - t0) * 1e3)
            res[name] = {
                "bit_exact_all_points": bool(exact),
                "retrieval_med_ms": float(np.median(t_ret)),
                "projection_med_ms": float(np.median(t_proj)),
                "end_to_end_med_ms": float(np.median(t_e2e)),
                "retrieval_ms": t_ret, "projection_ms": t_proj, "end_to_end_ms": t_e2e,
            }
            print(f"{name}: ret {res[name]['retrieval_med_ms']:.2f}  proj {res[name]['projection_med_ms']:.2f}  "
                  f"e2e {res[name]['end_to_end_med_ms']:.2f} ms  exact={exact}")

    # Lossy alternatives: same pure re-projection of already-materialized poses (no retrieval)
    from scipy.spatial.transform import Rotation
    qt = gt_poses.copy()
    qt[:, :, :3] = Rotation.from_quat(Rotation.from_matrix(gt_poses[:, :, :3]).as_quat()).as_matrix()
    f32 = gt_poses.astype(np.float32).astype(np.float64)
    for name, cand in [("quaternion_roundtrip", qt), ("float32_archive", f32)]:
        t_proj = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            _ = project(scan, cand)
            t_proj.append((time.perf_counter() - t0) * 1e3)
        lossy[name] = {"projection_med_ms": float(np.median(t_proj)), "projection_ms": t_proj}
        print(f"{name}: proj {lossy[name]['projection_med_ms']:.2f} ms")

    base = res["full_drive_lzma_portable"]["end_to_end_med_ms"]
    for name in res:
        res[name]["end_to_end_speedup_vs_full"] = base / res[name]["end_to_end_med_ms"]
    out = {
        "survey": f"KITTI-360 {DRIVE}", "window": [win_start, win_len],
        "points_per_scan": int(scan.shape[0]), "repeats": args.repeats,
        "python": platform.python_version(), "numpy": np.__version__,
        "platform": platform.platform(), "modes": res, "lossy_projection_only": lossy,
    }
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name in res:
        print(name, f"speedup {res[name]['end_to_end_speedup_vs_full']:.2f}x")


if __name__ == "__main__":
    main()
