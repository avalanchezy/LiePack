"""Extended Benchmarks for LiePack (MDPI Sensors):
  1. Exact Bit-Exact ALP-RD (SIGMOD '24), HDF5 Byte-Shuffle+Zstd, and
     Bitshuffle + Predictive XOR (Comp-CV / SO(3)) baselines across all 1,078 blocks.
  2. Expanded Multi-Regime LiePack-Adaptive+ (zero additional header overhead via
     16-bit method tag) with exact selection breakdown and measured encode/decode cost.
  3. Unified EuRoC MAV Sampling-Rate Sweep (200 -> 5 Hz) under BOTH Fixed Block Size
     (B=128) and Fixed 6.4 s Physical Window using identical T_wc loader (exact 20 Hz match).
  4. Theorem 2 Intermediate Bridge: Continuous Spectral Error -> XOR Leading Zero Bits ->
     Compressed Byte Saving correlations on KITTI-360 (452 blks) & EuRoC 20 Hz (217 blks).
  5. Binary export of all 1,078 Windows-Python Portable blocks & Drive 0009 for native
     WSL2 Linux C++17 (-ffp-contract=off) cross-OS/cross-language verification & speed benchmarks.
"""
from __future__ import annotations

import json
import lzma
import math
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import pearsonr, spearmanr
import zstandard as zstd

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from liepack import codec as lp

DATA_DIR = REPO_DIR / "data"
KITTI_DIR = DATA_DIR / "kitti360"
STAGE_DIR = REPO_DIR / "cpp_staging"
OUT_JSON = REPO_DIR / "results" / "extended_benchmarks_results.json"

ZSTD_C = zstd.ZstdCompressor(level=9, write_checksum=False, write_content_size=True, threads=0)
ZSTD_D = zstd.ZstdDecompressor()

EUROC_T_BC = np.array([
    [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
    [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768],
    [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------
def load_kitti360_split(role: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load KITTI-360 drives from standard poses.txt files under KITTI_DIR/<role>."""
    role_dir = KITTI_DIR / role
    drives = {}
    for pose_file in sorted(role_dir.rglob("poses.txt")):
        drives[pose_file.parent.name] = lp.load_pose_file(pose_file)
    if not drives:
        for txt_file in sorted(role_dir.glob("*.txt")):
            drives[txt_file.stem] = lp.load_pose_file(txt_file)
    return drives


def load_newer_college() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    nc_dir = DATA_DIR / "newer_college"
    seqs = {}
    for csv_path in sorted(nc_dir.glob("*.csv")):
        name = csv_path.stem.replace("__registered_poses", "")
        with open(csv_path, "r", encoding="utf-8") as fh:
            _ = fh.readline()
            first = fh.readline().strip()
        if "," in first:
            raw = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float64)
            ts_ns = raw[:, 0].astype(np.int64) * 1_000_000_000 + raw[:, 1].astype(np.int64)
            pos, quat = raw[:, 2:5], raw[:, 5:9]
        else:
            raw = np.loadtxt(csv_path, skiprows=1, dtype=np.float64)
            ts_ns = np.round(raw[:, 0] * 1e9).astype(np.int64)
            pos, quat = raw[:, 1:4], raw[:, 4:8]
        keep = np.concatenate([[True], np.diff(ts_ns) > 0])
        pos, quat = pos[keep], quat[keep]
        poses = np.zeros((len(pos), 3, 4), dtype="<f8")
        poses[:, :, :3] = Rotation.from_quat(quat).as_matrix()
        poses[:, :, 3] = pos
        seqs[name] = (np.arange(len(pos), dtype="<i4"), poses)
    return seqs


def load_euroc_mav(stride: int = 10) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    eu_dir = DATA_DIR / "euroc_mav"
    seqs = {}
    for csv_path in sorted(eu_dir.glob("*.csv")):
        name = csv_path.stem
        raw = np.loadtxt(csv_path, delimiter=",", comments="#", dtype=np.float64)[::stride]
        pos_wb = raw[:, 1:4]
        qw, qx, qy, qz = raw[:, 4], raw[:, 5], raw[:, 6], raw[:, 7]
        quat_xyzw = np.column_stack([qx, qy, qz, qw])
        t_wb = np.zeros((len(raw), 4, 4), dtype=np.float64)
        t_wb[:, :3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
        t_wb[:, :3, 3] = pos_wb
        t_wb[:, 3, 3] = 1.0
        t_wc = t_wb @ EUROC_T_BC
        poses = np.ascontiguousarray(t_wc[:, :3, :], dtype="<f8")
        seqs[name] = (np.arange(len(raw), dtype="<i4"), poses)
    return seqs


def iter_blocks(ids: np.ndarray, poses: np.ndarray, bsize: int):
    n = len(ids)
    for start in range(0, n, bsize):
        yield ids[start : start + bsize], poses[start : start + bsize]


# -----------------------------------------------------------------------------
# Bit Packing Helpers & Exact Bit-Exact ALP-RD (Afroozeh et al., SIGMOD 2024)
# -----------------------------------------------------------------------------
def _pack_bits(values: list[int], width: int) -> bytes:
    if width == 0 or not values:
        return b""
    acc = 0
    for v in values:
        acc = (acc << width) | v
    total_bits = len(values) * width
    n_bytes = (total_bits + 7) // 8
    pad = n_bytes * 8 - total_bits
    acc <<= pad
    return acc.to_bytes(n_bytes, "big")


def _unpack_bits(buf: bytes, count: int, width: int) -> list[int]:
    if width == 0 or count == 0:
        return [0] * count
    total_bits = count * width
    n_bytes = (total_bits + 7) // 8
    pad = n_bytes * 8 - total_bits
    acc = int.from_bytes(buf[:n_bytes], "big") >> pad
    mask = (1 << width) - 1
    out = [0] * count
    for i in range(count - 1, -1, -1):
        out[i] = acc & mask
        acc >>= width
    return out


def encode_alprd_column(col_u64: np.ndarray) -> bytes:
    """Exact bit-exact ALP-RD (SIGMOD '24) column encoder:
    Searches split point L in [4..16] top bits, builds top-8 dictionary (3-bit codes
    plus explicit exception list), and bit-packs bottom (64-L) bits verbatim.
    """
    n = int(col_u64.size)
    words = [int(x) for x in col_u64]
    best_blob = None

    for left_bits in (4, 6, 8, 10, 12, 14, 16):
        right_bits = 64 - left_bits
        rmask = (1 << right_bits) - 1
        lefts = [w >> right_bits for w in words]
        counts = Counter(lefts)
        # Up to 8 dictionary entries (exact ALP-RD max_dict=8, 3-bit dict code)
        top_keys = [k for k, _ in counts.most_common(8)]
        dict_map = {k: i for i, k in enumerate(top_keys)}
        dict_size = len(top_keys)
        code_bits = 0 if dict_size <= 1 else (dict_size - 1).bit_length()

        codes = []
        exc_pos = []
        exc_val = []
        for idx, lv in enumerate(lefts):
            if lv in dict_map:
                codes.append(dict_map[lv])
            else:
                codes.append(0)
                exc_pos.append(idx)
                exc_val.append(lv)

        rights = [w & rmask for w in words]
        # Serialize compactly:
        # 1B left_bits, 1B dict_size, 2B n_exc, dict entries (packed left_bits),
        # codes (packed code_bits), exc_pos (uint8/uint16), exc_val (packed left_bits), rights (packed right_bits)
        pos_bits = 8 if n <= 256 else 16
        hdr = struct.pack("<BBH", left_bits, dict_size, len(exc_pos))
        blob = (
            hdr
            + _pack_bits(top_keys, left_bits)
            + _pack_bits(codes, code_bits)
            + _pack_bits(exc_pos, pos_bits)
            + _pack_bits(exc_val, left_bits)
            + _pack_bits(rights, right_bits)
        )
        if best_blob is None or len(blob) < len(best_blob):
            best_blob = blob

    assert best_blob is not None
    return best_blob


def decode_alprd_column(buf: bytes, n: int) -> np.ndarray:
    left_bits, dict_size, n_exc = struct.unpack_from("<BBH", buf, 0)
    off = 4
    right_bits = 64 - left_bits
    code_bits = 0 if dict_size <= 1 else (dict_size - 1).bit_length()
    pos_bits = 8 if n <= 256 else 16

    def take(cnt: int, width: int) -> list[int]:
        nonlocal off
        nb = (cnt * width + 7) // 8
        vals = _unpack_bits(buf[off : off + nb], cnt, width)
        off += nb
        return vals

    dict_keys = take(dict_size, left_bits)
    codes = take(n, code_bits)
    exc_pos = take(n_exc, pos_bits)
    exc_val = take(n_exc, left_bits)
    rights = take(n, right_bits)

    lefts = [dict_keys[c] for c in codes]
    for p, v in zip(exc_pos, exc_val):
        lefts[p] = v
    words = [(lv << right_bits) | rv for lv, rv in zip(lefts, rights)]
    return np.array(words, dtype="<u8")


def encode_alprd_block(ids: np.ndarray, poses: np.ndarray, verify: bool = True) -> bytes:
    id_p = lp._encode_ids(ids)
    w = poses.reshape(-1, 12).view("<u8")
    n = len(ids)
    chunks = []
    lens = []
    for c in range(12):
        cb = encode_alprd_column(w[:, c])
        chunks.append(cb)
        lens.append(len(cb))
        if verify:
            rec = decode_alprd_column(cb, n)
            assert np.array_equal(rec, w[:, c]), f"ALP-RD decode mismatch col {c}"
    # 12 x uint16 chunk lengths (24 B) + column bitstreams
    pose_p = struct.pack("<12H", *lens) + b"".join(chunks)
    return lp.HEADER.pack(lp.MAGIC, n, 20, lp.PORTABLE_VERSION, len(id_p), len(pose_p)) + id_p + pose_p


# -----------------------------------------------------------------------------
# Bitshuffle & HDF5 Byte-Shuffle + Predictive XOR Codecs (Bit-Exact Verified)
# -----------------------------------------------------------------------------
def bitshuffle_matrix_u64(words_n12: np.ndarray) -> bytes:
    """Bitshuffle (n, 12) uint64 -> field x bit(64) x time packed bytes."""
    n = words_n12.shape[0]
    b = words_n12.view(np.uint8).reshape(n, 12, 8)
    bits = np.unpackbits(b, axis=2, bitorder="little")  # (n, 12, 64)
    trans = np.ascontiguousarray(bits.transpose(1, 2, 0))  # (12, 64, n)
    return np.packbits(trans, axis=2, bitorder="little").tobytes()


def bitunshuffle_matrix_u64(payload: bytes, n: int) -> np.ndarray:
    bpr = (n + 7) // 8
    packed = np.frombuffer(payload, dtype=np.uint8).reshape(12, 64, bpr)
    bits = np.unpackbits(packed, axis=2, bitorder="little")[:, :, :n]  # (12, 64, n)
    orig = np.ascontiguousarray(bits.transpose(2, 0, 1))  # (n, 12, 64)
    return np.packbits(orig, axis=2, bitorder="little").view("<u8").reshape(n, 12)


def encode_hdf5_byteshuffle_zstd(ids: np.ndarray, poses: np.ndarray, verify: bool = True) -> bytes:
    """Standard HDF5 row-major byte-shuffle: (n*12, 8) -> (8, n*12) + Zstd-9."""
    id_p = lp._encode_ids(ids)
    n = len(ids)
    raw_b = poses.reshape(n * 12).view(np.uint8).reshape(n * 12, 8)
    shuf = np.ascontiguousarray(raw_b.T).tobytes()
    pose_p = ZSTD_C.compress(shuf)
    if verify:
        rec_b = np.frombuffer(ZSTD_D.decompress(pose_p), dtype=np.uint8).reshape(8, n * 12).T.copy()
        rec_w = rec_b.view("<u8").reshape(n, 12)
        assert np.array_equal(rec_w, poses.reshape(n, 12).view("<u8"))
    return lp.HEADER.pack(lp.MAGIC, n, 21, lp.PORTABLE_VERSION, len(id_p), len(pose_p)) + id_p + pose_p


def encode_bitshuffle_raw(ids: np.ndarray, poses: np.ndarray, backend: str = "zstd", verify: bool = True) -> bytes:
    id_p = lp._encode_ids(ids)
    n = len(ids)
    w = poses.reshape(n, 12).view("<u8")
    shuf = bitshuffle_matrix_u64(w)
    pose_p = ZSTD_C.compress(shuf) if backend == "zstd" else lzma.compress(shuf, preset=6)
    if verify:
        raw_s = ZSTD_D.decompress(pose_p) if backend == "zstd" else lzma.decompress(pose_p)
        assert np.array_equal(bitunshuffle_matrix_u64(raw_s, n), w)
    tag = 7 if backend == "zstd" else 8
    return lp.HEADER.pack(lp.MAGIC, n, tag, lp.PORTABLE_VERSION, len(id_p), len(pose_p)) + id_p + pose_p


def encode_bitshuffle_pred(
    ids: np.ndarray, poses: np.ndarray, predictor: str, backend: str, verify: bool = True
) -> bytes:
    """Predictive XOR (Comp-CV or Portable SO(3)) followed by Bitshuffle + Zstd-9/LZMA-6."""
    id_p = lp._encode_ids(ids)
    n = len(ids)
    pred, kf = lp._predicted_sequence(poses, predictor)
    kf_bytes = poses[:kf].tobytes(order="C")
    if n > kf:
        act_w = poses[kf:].reshape(-1, 12).view("<u8")
        prd_w = pred[kf:].reshape(-1, 12).view("<u8")
        res_w = np.bitwise_xor(act_w, prd_w)
        shuf = bitshuffle_matrix_u64(res_w)
        comp = ZSTD_C.compress(shuf) if backend == "zstd" else lzma.compress(shuf, preset=6)
        if verify:
            raw_s = ZSTD_D.decompress(comp) if backend == "zstd" else lzma.decompress(comp)
            rec_res = bitunshuffle_matrix_u64(raw_s, n - kf)
            assert np.array_equal(rec_res, res_w)
            # Full inductive decode verification
            rec_p = np.empty_like(poses)
            rec_p[:kf] = np.frombuffer(kf_bytes, dtype="<f8").reshape(kf, 3, 4)
            for i in range(kf, n):
                p_i = (
                    lp._component_prediction(rec_p[i - 2], rec_p[i - 1])
                    if predictor == "component"
                    else lp._manifold_prediction_portable(rec_p[i - 2], rec_p[i - 1])
                )
                rec_p[i] = np.bitwise_xor(p_i.reshape(12).view("<u8"), rec_res[i - kf]).view("<f8").reshape(3, 4)
            assert np.array_equal(rec_p.view("<u8"), poses.view("<u8"))
    else:
        comp = b""
    pose_p = kf_bytes + comp
    tag = 9
    return lp.HEADER.pack(lp.MAGIC, n, tag, lp.PORTABLE_VERSION, len(id_p), len(pose_p)) + id_p + pose_p


def clz64_array(u64_arr: np.ndarray) -> np.ndarray:
    """Exact leading zero bit count for uint64 array (0..64)."""
    flat = u64_arr.ravel()
    out = np.empty(flat.size, dtype=np.int32)
    for i, val in enumerate(flat):
        v = int(val)
        out[i] = 64 if v == 0 else (64 - v.bit_length())
    return out.reshape(u64_arr.shape)


def parse_args():
    import argparse
    ap = argparse.ArgumentParser(description="LiePack extended benchmarks (ALP-RD, HDF5 shuffle, Adaptive+, rate sweep, XOR bridge)")
    ap.add_argument("--kitti360-dir", type=Path, default=KITTI_DIR, help="Directory with KITTI-360 split folders")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Root data directory containing newer_college/ and euroc_mav/")
    ap.add_argument("--stage-dir", type=Path, default=STAGE_DIR, help="Output folder for binary block exports used by the C++17 benchmark")
    ap.add_argument("--out", type=Path, default=OUT_JSON, help="Output JSON path")
    return ap.parse_args()


def main() -> None:
    global DATA_DIR, KITTI_DIR, STAGE_DIR, OUT_JSON
    args = parse_args()
    KITTI_DIR, DATA_DIR, STAGE_DIR, OUT_JSON = args.kitti360_dir, args.data_dir, args.stage_dir, args.out
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("[1/5] Loading all 3 platforms (KITTI-360 Final, Newer College 10 Hz, EuRoC MAV 20 Hz)...")
    k360_final = load_kitti360_split("final")
    nc_10 = load_newer_college()
    eu_20 = load_euroc_mav(stride=10)

    platforms = {
        "kitti360_final": k360_final,
        "euroc_mav_20hz": eu_20,
        "newer_college_10hz": nc_10,
    }

    results: dict = {}

    # -------------------------------------------------------------------------
    # PART 1 & 2: ALP-RD, HDF5 Byte-Shuffle, Bitshuffle+PredXOR, Adaptive+ (all 1,078 blocks)
    #             AND export all 1,078 blocks for native WSL2 C++17 cross-OS verification!
    # -------------------------------------------------------------------------
    print("[2/5] Running ALP-RD, HDF5-Shuffle, Bitshuffle+PredXOR & Expanded Adaptive+ across 1,078 blocks...")
    ext_codecs_summary = {}
    adaptive_plus_summary = {}
    staged_blocks_meta = []

    stage_file = STAGE_DIR / "all_1078_blocks.bin"
    with open(stage_file, "wb") as sf:
        sf.write(struct.pack("<I", 0))  # placeholder count
        total_staged = 0

        for pname, seqs in platforms.items():
            tots = {k: 0 for k in [
                "raw_100b", "alprd", "hdf5_byteshuffle_zstd",
                "raw_byteplane_zstd", "bitshuffle_zstd", "bitshuffle_lzma",
                "bitshuffle_compcv_zstd", "bitshuffle_so3_zstd", "bitshuffle_so3_lzma",
                "prev_xor_lzma", "comp_cv_lzma", "liepack_lzma", "liepack_zstd",
                "adaptive_2mode", "adaptive_plus_4mode", "adaptive_plus_5mode",
            ]}
            sel_2mode = Counter()
            sel_4mode = Counter()
            sel_5mode = Counter()
            enc_times = {k: [] for k in ["comp_cv_lzma", "liepack_lzma", "adaptive_2mode", "adaptive_plus_4mode"]}
            dec_times = {k: [] for k in ["comp_cv_lzma", "liepack_lzma", "adaptive_2mode"]}

            tot_poses = 0
            tot_blks = 0

            for sname, (ids, poses) in seqs.items():
                tot_poses += len(ids)
                tots["raw_100b"] += len(ids) * 100
                for b_ids, b_poses in iter_blocks(ids, poses, 128):
                    tot_blks += 1
                    n = len(b_ids)

                    # New baselines (all 100% bit-exact verified!)
                    b_alprd = encode_alprd_block(b_ids, b_poses, verify=True)
                    b_hdf5 = encode_hdf5_byteshuffle_zstd(b_ids, b_poses, verify=True)
                    b_bs_z = encode_bitshuffle_raw(b_ids, b_poses, "zstd", verify=True)
                    b_bs_l = encode_bitshuffle_raw(b_ids, b_poses, "lzma", verify=True)
                    b_bs_cc_z = encode_bitshuffle_pred(b_ids, b_poses, "component", "zstd", verify=True)
                    b_bs_so_z = encode_bitshuffle_pred(b_ids, b_poses, "manifold_portable", "zstd", verify=True)
                    b_bs_so_l = encode_bitshuffle_pred(b_ids, b_poses, "manifold_portable", "lzma", verify=True)

                    # Core ladder + timed encode/decode
                    b_rb_z = lp.encode(lp.RAW_BYTEPLANE, b_ids, b_poses, portable=True)
                    # Note: RAW_BYTEPLANE uses LZMA; compute Zstd version cleanly
                    id_p = lp._encode_ids(b_ids)
                    rb_z_p = ZSTD_C.compress(lp.field_byte_time_shuffle(b_poses.reshape(n, 12).view("<u8")))
                    b_rb_z = lp.HEADER.pack(lp.MAGIC, n, 1, lp.PORTABLE_VERSION, len(id_p), len(rb_z_p)) + id_p + rb_z_p

                    t_px0 = time.perf_counter()
                    b_px = lp.encode(lp.PREVIOUS_XOR, b_ids, b_poses, portable=True)
                    dt_px = (time.perf_counter() - t_px0) * 1000.0

                    t_cc0 = time.perf_counter()
                    b_cc = lp.encode(lp.MATCHED_COMPONENT, b_ids, b_poses, portable=True)
                    dt_cc = (time.perf_counter() - t_cc0) * 1000.0

                    t_so0 = time.perf_counter()
                    b_so = lp.encode(lp.LIEPACK_LZMA, b_ids, b_poses, portable=True)
                    dt_so = (time.perf_counter() - t_so0) * 1000.0

                    b_so_z = lp.encode(lp.LIEPACK_ZSTD, b_ids, b_poses, portable=True)

                    enc_times["comp_cv_lzma"].append(dt_cc)
                    enc_times["liepack_lzma"].append(dt_so)
                    enc_times["adaptive_2mode"].append(dt_cc + dt_so)
                    enc_times["adaptive_plus_4mode"].append(dt_cc + dt_so + dt_px)

                    # Measured Python decode latency for Comp-CV, LiePack-LZMA, and Adaptive 2-mode
                    t0d = time.perf_counter()
                    _, di, dp = lp.decode(b_cc)
                    dec_times["comp_cv_lzma"].append((time.perf_counter() - t0d) * 1000.0)
                    assert np.array_equal(di, b_ids) and np.array_equal(dp.view("<u8"), b_poses.view("<u8"))

                    t0d = time.perf_counter()
                    _, di, dp = lp.decode(b_so)
                    dec_times["liepack_lzma"].append((time.perf_counter() - t0d) * 1000.0)
                    assert np.array_equal(di, b_ids) and np.array_equal(dp.view("<u8"), b_poses.view("<u8"))

                    # Adaptive 2-mode: {Comp-CV+LZMA, SO(3)+LZMA} (zero extra header bytes!)
                    chosen_2 = b_so if len(b_so) <= len(b_cc) else b_cc
                    mode_2 = "so3_lzma" if len(b_so) <= len(b_cc) else "comp_cv_lzma"
                    sel_2mode[mode_2] += 1
                    dec_times["adaptive_2mode"].append(
                        dec_times["liepack_lzma"][-1] if mode_2 == "so3_lzma" else dec_times["comp_cv_lzma"][-1]
                    )

                    # Adaptive+ 4-mode: {Bitshuffle+Zstd, Prev-XOR+LZMA, Comp-CV+LZMA, SO(3)+LZMA} (zero extra header bytes!)
                    cands_4 = [
                        ("so3_lzma", len(b_so)),
                        ("comp_cv_lzma", len(b_cc)),
                        ("prev_xor_lzma", len(b_px)),
                        ("bitshuffle_zstd", len(b_bs_z)),
                    ]
                    m4, sz4 = min(cands_4, key=lambda x: x[1])
                    sel_4mode[m4] += 1

                    # Adaptive+ 5-mode: also includes Bitshuffle+SO(3) XOR+Zstd
                    cands_5 = cands_4 + [("bitshuffle_so3_zstd", len(b_bs_so_z))]
                    m5, sz5 = min(cands_5, key=lambda x: x[1])
                    sel_5mode[m5] += 1

                    tots["alprd"] += len(b_alprd)
                    tots["hdf5_byteshuffle_zstd"] += len(b_hdf5)
                    tots["raw_byteplane_zstd"] += len(b_rb_z)
                    tots["bitshuffle_zstd"] += len(b_bs_z)
                    tots["bitshuffle_lzma"] += len(b_bs_l)
                    tots["bitshuffle_compcv_zstd"] += len(b_bs_cc_z)
                    tots["bitshuffle_so3_zstd"] += len(b_bs_so_z)
                    tots["bitshuffle_so3_lzma"] += len(b_bs_so_l)
                    tots["prev_xor_lzma"] += len(b_px)
                    tots["comp_cv_lzma"] += len(b_cc)
                    tots["liepack_lzma"] += len(b_so)
                    tots["liepack_zstd"] += len(b_so_z)
                    tots["adaptive_2mode"] += len(chosen_2)
                    tots["adaptive_plus_4mode"] += sz4
                    tots["adaptive_plus_5mode"] += sz5

                    # Write staged record for WSL2 C++17 cross-OS bit-exact verification:
                    # [uint32 n][uint32 len_lzma][uint32 len_zstd][ids: n*4B][poses: n*96B][b_so][b_so_z]
                    p_code = {"kitti360_final": 0, "euroc_mav_20hz": 1, "newer_college_10hz": 2}[pname]
                    sf.write(struct.pack("<IIII", p_code, n, len(b_so), len(b_so_z)))
                    sf.write(b_ids.tobytes())
                    sf.write(b_poses.tobytes())
                    sf.write(b_so)
                    sf.write(b_so_z)
                    total_staged += 1

            ext_codecs_summary[pname] = {
                "total_poses": tot_poses,
                "total_blocks": tot_blks,
                "codecs": {
                    k: {
                        "total_bytes": tots[k],
                        "bytes_per_pose": tots[k] / tot_poses,
                        "saving_vs_raw_pct": 100.0 * (1.0 - tots[k] / tots["raw_100b"]),
                    }
                    for k in tots
                },
            }
            adaptive_plus_summary[pname] = {
                "sel_2mode": dict(sel_2mode),
                "sel_4mode": dict(sel_4mode),
                "sel_5mode": dict(sel_5mode),
                "python_enc_med_ms": {k: float(np.median(v)) for k, v in enc_times.items()},
                "python_dec_med_ms": {k: float(np.median(v)) for k, v in dec_times.items()},
                "python_dec_p95_ms": {k: float(np.percentile(v, 95)) for k, v in dec_times.items()},
            }
            print(
                f"  {pname:20s}: ALP-RD={tots['alprd']/tot_poses:.2f} | HDF5-Shuf={tots['hdf5_byteshuffle_zstd']/tot_poses:.2f} | "
                f"BS+Zstd={tots['bitshuffle_zstd']/tot_poses:.2f} | BS+SO3+Z={tots['bitshuffle_so3_zstd']/tot_poses:.2f} | "
                f"BS+SO3+L={tots['bitshuffle_so3_lzma']/tot_poses:.2f} | LP-LZMA={tots['liepack_lzma']/tot_poses:.2f} | "
                f"Adapt2={tots['adaptive_2mode']/tot_poses:.2f} | Adapt4+={tots['adaptive_plus_4mode']/tot_poses:.2f} | Adapt5+={tots['adaptive_plus_5mode']/tot_poses:.2f}"
            )

        sf.seek(0)
        sf.write(struct.pack("<I", total_staged))

    results["extended_codecs_summary"] = ext_codecs_summary
    results["adaptive_plus_summary"] = adaptive_plus_summary

    # Export KITTI-360 Drive 0009 raw stream for C++ disk-backed random-access benchmark
    d0009_ids, d0009_poses = k360_final["2013_05_28_drive_0009_sync"]
    d0009_file = STAGE_DIR / "d0009_raw.bin"
    with open(d0009_file, "wb") as df:
        df.write(struct.pack("<I", len(d0009_ids)))
        df.write(d0009_ids.tobytes())
        df.write(d0009_poses.tobytes())
    print(f"  [OK] Staged {total_staged} blocks -> {stage_file} and Drive 0009 ({len(d0009_ids)} poses) -> {d0009_file}")

    # -------------------------------------------------------------------------
    # PART 3: Unified EuRoC Sampling-Rate Sweep (Fixed B=128 AND Fixed 6.4s)
    #         using identical t_wb @ EUROC_T_BC loader!
    # -------------------------------------------------------------------------
    print("[3/5] Running Unified EuRoC Sampling-Rate Sweep (Fixed B=128 & Fixed 6.4 s)...")
    rate_configs = [
        ("200Hz", 1, 1280),
        ("50Hz", 4, 320),
        ("20Hz", 10, 128),
        ("10Hz", 20, 64),
        ("5Hz", 40, 32),
    ]
    unified_euroc_rates = {}
    for rlbl, stride, b_win in rate_configs:
        seqs_r = load_euroc_mav(stride=stride)
        entry = {}
        for mode_name, bsz in [("fixed_b128", 128), ("fixed_6p4s", b_win)]:
            tot_p, tot_b = 0, 0
            c_lz, c_cc, c_so = 0, 0, 0
            w_cnt, t_cnt, l_cnt = 0, 0, 0
            thetas = []
            for _, (ids, poses) in seqs_r.items():
                tot_p += len(ids)
                for b_ids, b_poses in iter_blocks(ids, poses, bsz):
                    tot_b += 1
                    c_lz += len(lp.encode(lp.INTERLEAVED, b_ids, b_poses, portable=True))
                    l_cc = len(lp.encode(lp.MATCHED_COMPONENT, b_ids, b_poses, portable=True))
                    l_so = len(lp.encode(lp.LIEPACK_LZMA, b_ids, b_poses, portable=True))
                    c_cc += l_cc
                    c_so += l_so
                    if l_so < l_cc:
                        w_cnt += 1
                    elif l_so > l_cc:
                        l_cnt += 1
                    else:
                        t_cnt += 1
                    if len(b_poses) >= 2:
                        r0, r1 = b_poses[:-1, :, :3], b_poses[1:, :, :3]
                        tr = np.einsum("nij,nij->n", r0, r1)
                        th = np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)) * 1000.0
                        thetas.append(float(np.mean(th)))
            nt = w_cnt + l_cnt
            entry[mode_name] = {
                "block_size": bsz,
                "poses": tot_p,
                "blocks": tot_b,
                "mean_theta_mrad": float(np.mean(thetas)),
                "ilz_bpp": c_lz / tot_p,
                "comp_bpp": c_cc / tot_p,
                "liepack_bpp": c_so / tot_p,
                "vs_raw_pct": 100.0 * (1.0 - c_so / (tot_p * 100.0)),
                "delta_bytes": c_cc - c_so,
                "so3_vs_comp_pct": 100.0 * (c_cc - c_so) / c_cc,
                "wins": w_cnt,
                "ties": t_cnt,
                "losses": l_cnt,
                "non_tied_win_pct": 100.0 * w_cnt / nt if nt else 100.0,
            }
        unified_euroc_rates[rlbl] = entry
        e1, e2 = entry["fixed_b128"], entry["fixed_6p4s"]
        print(
            f"  {rlbl:6s}: B=128 -> {e1['liepack_bpp']:.2f} B/p (+{e1['so3_vs_comp_pct']:.3f}%, +{e1['delta_bytes']} B) | "
            f"6.4s (B={b_win:4d}) -> {e2['liepack_bpp']:.2f} B/p (+{e2['so3_vs_comp_pct']:.3f}%, +{e2['delta_bytes']} B)"
        )
    results["unified_euroc_rate_scaling"] = unified_euroc_rates

    # -------------------------------------------------------------------------
    # PART 4: Theorem 2 Intermediate Causal Bridge
    #         (Spectral Error Advantage -> XOR Leading-Zero Bits -> Compressed Bytes)
    # -------------------------------------------------------------------------
    print("[4/5] Computing Theorem 2 intermediate bridge (Spectral Error -> XOR Leading Zeros -> Compressed Bytes)...")
    bridge_results = {}
    for pname, seqs in [("kitti360_final", k360_final), ("euroc_mav_20hz", eu_20)]:
        d_err_list, d_lz_list, d_lz_tot_list, d_bytes_list, th_list = [], [], [], [], []
        lz_cmp_all, lz_man_all = [], []
        for _, (ids, poses) in seqs.items():
            for b_ids, b_poses in iter_blocks(ids, poses, 128):
                n = len(b_ids)
                if n < 3:
                    continue
                pred_cmp, _ = lp._predicted_sequence(b_poses, "component")
                pred_man, _ = lp._predicted_sequence(b_poses, "manifold_portable")

                R_act = b_poses[2:, :, :3]
                R_cmp = pred_cmp[2:, :, :3]
                R_man = pred_man[2:, :, :3]

                # Spectral norm error per step
                err_cmp = np.linalg.norm(R_act - R_cmp, ord=2, axis=(1, 2))
                err_man = np.linalg.norm(R_act - R_man, ord=2, axis=(1, 2))
                d_err = float(np.mean(err_cmp - err_man))

                # Exact XOR leading zeros on the 9 rotation fields
                w_act = R_act.reshape(-1, 9).view("<u8")
                w_cmp = R_cmp.reshape(-1, 9).view("<u8")
                w_man = R_man.reshape(-1, 9).view("<u8")
                lz_cmp = clz64_array(np.bitwise_xor(w_act, w_cmp))
                lz_man = clz64_array(np.bitwise_xor(w_act, w_man))
                d_lz_per_entry = float(np.mean(lz_man - lz_cmp))
                d_lz_total_bits = float(np.sum(lz_man - lz_cmp))

                # Actual compressed byte delta
                l_cc = len(lp.encode(lp.MATCHED_COMPONENT, b_ids, b_poses, portable=True))
                l_so = len(lp.encode(lp.LIEPACK_LZMA, b_ids, b_poses, portable=True))
                d_bytes = l_cc - l_so

                r0, r1 = b_poses[:-1, :, :3], b_poses[1:, :, :3]
                th = np.arccos(np.clip((np.einsum("nij,nij->n", r0, r1) - 1.0) * 0.5, -1.0, 1.0)) * 1000.0

                d_err_list.append(d_err)
                d_lz_list.append(d_lz_per_entry)
                d_lz_tot_list.append(d_lz_total_bits)
                d_bytes_list.append(d_bytes)
                th_list.append(float(np.mean(th)))
                lz_cmp_all.append(float(np.mean(lz_cmp)))
                lz_man_all.append(float(np.mean(lz_man)))

        a_err = np.array(d_err_list)
        a_lz = np.array(d_lz_list)
        a_lzt = np.array(d_lz_tot_list)
        a_b = np.array(d_bytes_list)
        a_th = np.array(th_list)

        bridge_results[pname] = {
            "blocks": len(a_b),
            "mean_lz_bits_comp": float(np.mean(lz_cmp_all)),
            "mean_lz_bits_so3": float(np.mean(lz_man_all)),
            "mean_delta_lz_bits_per_entry": float(np.mean(a_lz)),
            "mean_delta_lz_bits_per_block": float(np.mean(a_lzt)),
            "mean_delta_bytes_per_block": float(np.mean(a_b)),
            "lz_bits_to_bytes_efficiency_pct": float(100.0 * np.mean(a_b) / (np.mean(a_lzt) / 8.0)) if np.mean(a_lzt) > 0 else 0.0,
            "spearman_theta_vs_delta_lz": float(spearmanr(a_th, a_lz).statistic),
            "spearman_delta_err_vs_delta_lz": float(spearmanr(a_err, a_lz).statistic),
            "spearman_delta_lz_vs_delta_bytes": float(spearmanr(a_lz, a_b).statistic),
            "pearson_delta_lz_tot_vs_delta_bytes": float(pearsonr(a_lzt, a_b).statistic),
            "spearman_delta_err_vs_delta_bytes": float(spearmanr(a_err, a_b).statistic),
        }
        br = bridge_results[pname]
        print(
            f"  {pname:16s}: ΔLZ={br['mean_delta_lz_bits_per_entry']:+.3f} bits/entry ({br['mean_delta_lz_bits_per_block']:+.1f} bits/blk -> "
            f"{br['mean_delta_bytes_per_block']:+.2f} B/blk, eff={br['lz_bits_to_bytes_efficiency_pct']:.1f}%) | "
            f"ρ(Δerr,ΔLZ)={br['spearman_delta_err_vs_delta_lz']:.3f} | ρ(ΔLZ,ΔB)={br['spearman_delta_lz_vs_delta_bytes']:.3f} | "
            f"r(ΔLZ_tot,ΔB)={br['pearson_delta_lz_tot_vs_delta_bytes']:.3f}"
        )

    results["theorem2_intermediate_bridge"] = bridge_results
    results["elapsed_sec"] = time.perf_counter() - t0
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[5/5] Saved {OUT_JSON} in {results['elapsed_sec']:.1f}s!")


if __name__ == "__main__":
    main()
