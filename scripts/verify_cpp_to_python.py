"""Reverse cross-language check: decode C++17-encoded LiePack blocks in Python.

Reads the export file written by ``cpp/liepack_portable.cpp`` (4th argument) and
verifies every LiePack-LZMA and LiePack-Zstd block bit-exactly with the production
decoder, plus every LiePack-LZMA block with the independent scalar reference decoder.

Usage:
    python scripts/verify_cpp_to_python.py cpp_encoded_all.bin
"""
from __future__ import annotations

import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from liepack import codec as lp  # noqa: E402

PLATFORMS = {0: "kitti360", 1: "euroc_mav_20hz", 2: "newer_college"}


def main(path: Path) -> dict:
    data = path.read_bytes()
    (count,) = struct.unpack_from("<I", data, 0)
    off = 4
    ok = Counter()
    tot = Counter()
    poses_total = 0
    for _ in range(count):
        p_code, n, l_len, z_len = struct.unpack_from("<4I", data, off)
        off += 16
        ids = np.frombuffer(data, dtype="<i4", count=n, offset=off); off += 4 * n
        ref = np.frombuffer(data, dtype="<u8", count=12 * n, offset=off); off += 96 * n
        blob_l = data[off:off + l_len]; off += l_len
        blob_z = data[off:off + z_len]; off += z_len
        name = PLATFORMS.get(p_code, str(p_code))
        poses_total += n
        for tag, blob in (("lzma", blob_l), ("zstd", blob_z)):
            _, d_ids, d_poses = lp.decode(blob)
            good = np.array_equal(d_ids, ids) and np.array_equal(
                np.ascontiguousarray(d_poses, dtype="<f8").view("<u8").ravel(), ref)
            tot[(name, tag)] += 1
            ok[(name, tag)] += int(good)
        _, r_ids, r_poses = lp.decode_portable_reference(blob_l)
        good = np.array_equal(r_ids, ids) and np.array_equal(
            np.ascontiguousarray(r_poses, dtype="<f8").view("<u8").ravel(), ref)
        tot[(name, "lzma_reference")] += 1
        ok[(name, "lzma_reference")] += int(good)
    assert off == len(data), "trailing bytes in export file"
    summary = {f"{k[0]}/{k[1]}": f"{ok[k]}/{tot[k]}" for k in sorted(tot)}
    summary["total_blocks"] = count
    summary["total_poses"] = poses_total
    summary["all_exact"] = all(ok[k] == tot[k] for k in tot)
    return summary


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
