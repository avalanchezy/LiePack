"""LiePack: Bit-exact block-indexed lossless codec for 6-DoF rigid-body trajectories.

Implements:
- 24-byte self-contained physical block headers with Zstandard-9 delta frame-ID streams
- Dual-path SE(3) predictive coding: causal SO(3) right-group composition for rotations
  paired with linear constant-velocity extrapolation for translations
- Normative Portable IEEE-754 binary64 non-contracted arithmetic contract (profile 2)
- 64-bit XOR residuals with field-byte-time columnar byteplane transposition
- Dual archival (LZMA-6) and interactive (Zstd-9) entropy backends
- Session-level [min_id, max_id] block directory for O(log M) temporal slice queries
"""

from __future__ import annotations

import bisect
import lzma
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zstandard as zstd

INTERLEAVED = "interleaved_lzma"
RAW_BYTEPLANE = "raw_byteplane_lzma"
PREVIOUS_XOR = "previous_xor_byteplane_lzma"
MATCHED_COMPONENT = "component_cv_xor_byteplane_lzma"
CANDIDATE = "manifold_cv_xor_byteplane_lzma"
LIEPACK_LZMA = CANDIDATE
LIEPACK_ZSTD = "manifold_cv_xor_byteplane_zstd"
COMPONENT_ZSTD = "component_cv_xor_byteplane_zstd"
BITSHUFFLE_ZSTD = "bitshuffle_zstd"
BITSHUFFLE_LZMA = "bitshuffle_lzma"

METHODS = (
    INTERLEAVED,
    RAW_BYTEPLANE,
    PREVIOUS_XOR,
    MATCHED_COMPONENT,
    CANDIDATE,
    LIEPACK_ZSTD,
    COMPONENT_ZSTD,
    BITSHUFFLE_ZSTD,
    BITSHUFFLE_LZMA,
)

MAGIC = b"LIEPACK\0"
VERSION = 1           # Profile 1: Host-BLAS (fast local vectorized kernel)
PORTABLE_VERSION = 2  # Profile 2: Portable non-contracted IEEE-754 binary64 (default)
HEADER = struct.Struct("<8sIHHII")
CONTAINER_HEADER_BYTES = HEADER.size
LZMA_PRESET = 6
ZSTD = zstd.ZstdCompressor(
    level=9,
    write_checksum=False,
    write_content_size=True,
    threads=0,
)
UNZSTD = zstd.ZstdDecompressor()


def load_pose_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load exact int32 frame IDs and row-major 3x4 IEEE-754 binary64 matrices."""
    raw = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if raw.ndim != 2 or raw.shape[1] != 13:
        raise ValueError("pose file must contain frame_id plus 12 matrix values")
    ids64 = raw[:, 0].astype(np.int64)
    if not np.array_equal(ids64.astype(np.float64), raw[:, 0]):
        raise ValueError("pose frame IDs must be exact integers")
    if np.any(np.diff(ids64) <= 0):
        raise ValueError("pose frame IDs must be strictly increasing")
    info = np.iinfo(np.int32)
    if ids64[0] < info.min or ids64[-1] > info.max:
        raise ValueError("pose frame IDs must fit int32")
    poses = np.ascontiguousarray(raw[:, 1:].reshape(-1, 3, 4), dtype="<f8")
    if not np.all(np.isfinite(poses)):
        raise ValueError("pose matrices must be finite")
    return ids64.astype("<i4"), poses


def _validate_inputs(ids: np.ndarray, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frame_ids = np.ascontiguousarray(ids, dtype="<i4")
    matrices = np.ascontiguousarray(poses, dtype="<f8")
    if frame_ids.ndim != 1 or matrices.shape != (frame_ids.size, 3, 4):
        raise ValueError("frame IDs and poses must have shapes [N] and [N,3,4]")
    if frame_ids.size == 0 or np.any(np.diff(frame_ids.astype(np.int64)) <= 0):
        raise ValueError("frame IDs must be nonempty and strictly increasing")
    if not np.all(np.isfinite(matrices)):
        raise ValueError("pose matrices must be finite")
    return frame_ids, matrices


def partition_pose_blocks(
    ids: np.ndarray, poses: np.ndarray, block_size: int = 128
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Partition a trajectory into consecutive blocks of at most block_size poses."""
    frame_ids, matrices = _validate_inputs(ids, poses)
    if block_size <= 0:
        raise ValueError("block size must be positive")
    return tuple(
        (frame_ids[start : start + block_size], matrices[start : start + block_size])
        for start in range(0, len(frame_ids), block_size)
    )


def _encode_ids(ids: np.ndarray) -> bytes:
    deltas = np.empty(ids.size, dtype="<i4")
    deltas[0] = ids[0]
    deltas[1:] = np.diff(ids.astype(np.int64)).astype("<i4")
    return ZSTD.compress(deltas.tobytes())


def _decode_ids(payload: bytes, count: int) -> np.ndarray:
    deltas = np.frombuffer(UNZSTD.decompress(payload), dtype="<i4").copy()
    if deltas.size != count:
        raise ValueError("frame-ID stream count changed")
    output = np.empty(count, dtype="<i4")
    output[0] = deltas[0]
    if count > 1:
        absolute = np.cumsum(deltas[1:].astype(np.int64), dtype=np.int64)
        absolute += int(deltas[0])
        output[1:] = absolute.astype("<i4")
    if np.any(np.diff(output.astype(np.int64)) <= 0):
        raise ValueError("decoded frame IDs are not strictly increasing")
    return output


def field_byte_time_shuffle(words: np.ndarray) -> bytes:
    """Serialize uint64 words in field x byte x time columnar order."""
    values = np.ascontiguousarray(words, dtype="<u8")
    if values.ndim != 2 or values.shape[1] != 12:
        raise ValueError("word array must have shape [time, 12]")
    byte_cube = values.view(np.uint8).reshape(values.shape[0], 12, 8)
    return byte_cube.transpose(1, 2, 0).copy().tobytes()


def field_byte_time_unshuffle(payload: bytes, count: int) -> np.ndarray:
    expected = count * 12 * 8
    if len(payload) != expected:
        raise ValueError("byteplane payload length changed")
    shuffled = np.frombuffer(payload, dtype=np.uint8).reshape(12, 8, count)
    time_field_byte = shuffled.transpose(2, 0, 1).copy()
    return time_field_byte.view("<u8").reshape(count, 12)


def _component_prediction(previous2: np.ndarray, previous1: np.ndarray) -> np.ndarray:
    return 2.0 * previous1 - previous2


def _manifold_prediction(previous2: np.ndarray, previous1: np.ndarray) -> np.ndarray:
    predicted = np.empty((3, 4), dtype="<f8")
    r0, r1 = previous2[:, :3], previous1[:, :3]
    predicted[:, :3] = r1 @ (r0.T @ r1)
    predicted[:, 3] = 2.0 * previous1[:, 3] - previous2[:, 3]
    return predicted


def _dot3_binary64(left: np.ndarray, right: np.ndarray) -> float:
    """Normative non-contracted three-term IEEE-754 binary64 dot product."""
    value = 0.0
    for index in range(3):
        product = float(left[index]) * float(right[index])
        value = value + product
    return value


def _manifold_prediction_portable(
    previous2: np.ndarray, previous1: np.ndarray
) -> np.ndarray:
    """Portable IEEE-754 predictor without BLAS calls or FMA contraction."""
    inner = np.empty((3, 3), dtype="<f8")
    for row in range(3):
        for column in range(3):
            inner[row, column] = _dot3_binary64(previous2[:, row], previous1[:, column])
    predicted = np.empty((3, 4), dtype="<f8")
    for row in range(3):
        for column in range(3):
            predicted[row, column] = _dot3_binary64(previous1[row, :3], inner[:, column])
        predicted[row, 3] = (
            float(previous1[row, 3]) + float(previous1[row, 3])
        ) - float(previous2[row, 3])
    return predicted


def predictive_keyframe_count(predictor: str, count: int) -> int:
    if predictor not in {"previous", "component", "manifold", "manifold_portable"}:
        raise ValueError(f"unknown predictor: {predictor}")
    if count < 1:
        raise ValueError("predictive block must be nonempty")
    if count <= 2:
        return count
    return 1 if predictor == "previous" else 2


def _predicted_sequence(poses: np.ndarray, predictor: str) -> tuple[np.ndarray, int]:
    keyframes = predictive_keyframe_count(predictor, len(poses))
    predicted = np.empty_like(poses)
    predicted[:keyframes] = poses[:keyframes]
    for index in range(keyframes, len(poses)):
        if predictor == "previous":
            predicted[index] = poses[index - 1]
        elif predictor == "component":
            predicted[index] = _component_prediction(poses[index - 2], poses[index - 1])
        elif predictor == "manifold":
            predicted[index] = _manifold_prediction(poses[index - 2], poses[index - 1])
        elif predictor == "manifold_portable":
            predicted[index] = _manifold_prediction_portable(poses[index - 2], poses[index - 1])
        else:
            raise ValueError(f"unknown predictor: {predictor}")
    return predicted, keyframes


def _encode_predictive(poses: np.ndarray, predictor: str, backend: str = "lzma") -> bytes:
    predicted, keyframes = _predicted_sequence(poses, predictor)
    actual_words = poses[keyframes:].reshape(-1, 12).view("<u8")
    predicted_words = predicted[keyframes:].reshape(-1, 12).view("<u8")
    residual = np.bitwise_xor(actual_words, predicted_words)
    key_payload = poses[:keyframes].tobytes(order="C")
    shuffled = field_byte_time_shuffle(residual)
    if backend == "lzma":
        residual_payload = lzma.compress(shuffled, preset=LZMA_PRESET)
    elif backend == "zstd":
        residual_payload = ZSTD.compress(shuffled)
    else:
        raise ValueError(f"unknown backend: {backend}")
    return key_payload + residual_payload


def _decode_predictive(
    payload: bytes, count: int, predictor: str, backend: str = "lzma"
) -> np.ndarray:
    keyframes = predictive_keyframe_count(predictor, count)
    key_bytes = keyframes * 12 * 8
    if len(payload) < key_bytes:
        raise ValueError("predictive payload is shorter than its keyframes")
    poses = np.empty((count, 3, 4), dtype="<f8")
    poses[:keyframes] = np.frombuffer(payload[:key_bytes], dtype="<f8").reshape(keyframes, 3, 4)
    raw_res = lzma.decompress(payload[key_bytes:]) if backend == "lzma" else UNZSTD.decompress(payload[key_bytes:])
    residual = field_byte_time_unshuffle(raw_res, count - keyframes)
    for index in range(keyframes, count):
        if predictor == "previous":
            predicted = poses[index - 1]
        elif predictor == "component":
            predicted = _component_prediction(poses[index - 2], poses[index - 1])
        elif predictor == "manifold":
            predicted = _manifold_prediction(poses[index - 2], poses[index - 1])
        elif predictor == "manifold_portable":
            predicted = _manifold_prediction_portable(poses[index - 2], poses[index - 1])
        else:
            raise ValueError(f"unknown predictor: {predictor}")
        words = np.bitwise_xor(predicted.reshape(12).view("<u8"), residual[index - keyframes])
        poses[index] = words.view("<f8").reshape(3, 4)
    return poses


def _pack_container(
    method: str,
    count: int,
    ids_payload: bytes,
    pose_payload: bytes,
    *,
    version: int = VERSION,
) -> bytes:
    tag = METHODS.index(method)
    header = HEADER.pack(MAGIC, count, tag, version, len(ids_payload), len(pose_payload))
    return header + ids_payload + pose_payload


def bitshuffle_words(words: np.ndarray) -> bytes:
    """Serialize [time, 12] uint64 words in field x bit(64) x time packed order."""
    values = np.ascontiguousarray(words, dtype="<u8")
    byte_cube = values.view(np.uint8).reshape(values.shape[0], 12, 8)
    bits = np.unpackbits(byte_cube, axis=2, bitorder="little")
    trans = np.ascontiguousarray(bits.transpose(1, 2, 0))
    return np.packbits(trans, axis=2, bitorder="little").tobytes()


def bitunshuffle_words(payload: bytes, count: int) -> np.ndarray:
    bpr = (count + 7) // 8
    packed = np.frombuffer(payload, dtype=np.uint8).reshape(12, 64, bpr)
    bits = np.unpackbits(packed, axis=2, bitorder="little")[:, :, :count]
    orig = np.ascontiguousarray(bits.transpose(2, 0, 1))
    return np.packbits(orig, axis=2, bitorder="little").view("<u8").reshape(count, 12)


def encode(method: str, ids: np.ndarray, poses: np.ndarray, *, portable: bool = False) -> bytes:
    frame_ids, matrices = _validate_inputs(ids, poses)
    ids_payload = _encode_ids(frame_ids)
    ver = PORTABLE_VERSION if portable else VERSION
    if method == INTERLEAVED:
        pose_payload = lzma.compress(matrices.tobytes(order="C"), preset=LZMA_PRESET)
    elif method == RAW_BYTEPLANE:
        words = matrices.reshape(-1, 12).view("<u8")
        pose_payload = lzma.compress(field_byte_time_shuffle(words), preset=LZMA_PRESET)
    elif method == PREVIOUS_XOR:
        pose_payload = _encode_predictive(matrices, "previous", "lzma")
    elif method == MATCHED_COMPONENT:
        pose_payload = _encode_predictive(matrices, "component", "lzma")
    elif method == CANDIDATE:
        pose_payload = _encode_predictive(matrices, "manifold_portable" if portable else "manifold", "lzma")
    elif method == LIEPACK_ZSTD:
        pose_payload = _encode_predictive(matrices, "manifold_portable" if portable else "manifold", "zstd")
    elif method == COMPONENT_ZSTD:
        pose_payload = _encode_predictive(matrices, "component", "zstd")
    elif method == BITSHUFFLE_ZSTD:
        words = matrices.reshape(-1, 12).view("<u8")
        pose_payload = ZSTD.compress(bitshuffle_words(words))
    elif method == BITSHUFFLE_LZMA:
        words = matrices.reshape(-1, 12).view("<u8")
        pose_payload = lzma.compress(bitshuffle_words(words), preset=LZMA_PRESET)
    else:
        raise ValueError(f"unknown method: {method}")
    return _pack_container(method, frame_ids.size, ids_payload, pose_payload, version=ver)


def encode_adaptive(
    ids: np.ndarray,
    poses: np.ndarray,
    *,
    candidates: tuple[str, ...] = (LIEPACK_LZMA, MATCHED_COMPONENT, PREVIOUS_XOR, BITSHUFFLE_ZSTD),
    portable: bool = True,
) -> bytes:
    """Select the smallest block container across candidates with zero extra header bytes."""
    blobs = [encode(m, ids, poses, portable=portable) for m in candidates]
    return min(blobs, key=len)


def encode_portable_candidate(ids: np.ndarray, poses: np.ndarray) -> bytes:
    """Encode a portable IEEE-754 LiePack-LZMA block container."""
    return encode(CANDIDATE, ids, poses, portable=True)


def decode(stream: bytes) -> tuple[str, np.ndarray, np.ndarray]:
    if len(stream) < HEADER.size:
        raise ValueError("container is shorter than its header")
    magic, count, tag, version, ids_length, pose_length = HEADER.unpack_from(stream)
    if magic != MAGIC or version not in {VERSION, PORTABLE_VERSION} or tag >= len(METHODS) or count == 0:
        raise ValueError("unsupported LiePack container header")
    if len(stream) != HEADER.size + ids_length + pose_length:
        raise ValueError("container length fields do not match stream size")
    method = METHODS[tag]
    ids_start = HEADER.size
    pose_start = ids_start + ids_length
    ids = _decode_ids(stream[ids_start:pose_start], count)
    pose_payload = stream[pose_start:]
    if method == INTERLEAVED:
        poses = np.frombuffer(lzma.decompress(pose_payload), dtype="<f8").copy().reshape(count, 3, 4)
    elif method == RAW_BYTEPLANE:
        words = field_byte_time_unshuffle(lzma.decompress(pose_payload), count)
        poses = words.view("<f8").reshape(count, 3, 4).copy()
    elif method == PREVIOUS_XOR:
        poses = _decode_predictive(pose_payload, count, "previous", "lzma")
    elif method == MATCHED_COMPONENT:
        poses = _decode_predictive(pose_payload, count, "component", "lzma")
    elif method == CANDIDATE:
        pred = "manifold_portable" if version == PORTABLE_VERSION else "manifold"
        poses = _decode_predictive(pose_payload, count, pred, "lzma")
    elif method == LIEPACK_ZSTD:
        pred = "manifold_portable" if version == PORTABLE_VERSION else "manifold"
        poses = _decode_predictive(pose_payload, count, pred, "zstd")
    elif method == COMPONENT_ZSTD:
        poses = _decode_predictive(pose_payload, count, "component", "zstd")
    elif method == BITSHUFFLE_ZSTD:
        words = bitunshuffle_words(UNZSTD.decompress(pose_payload), count)
        poses = words.view("<f8").reshape(count, 3, 4).copy()
    elif method == BITSHUFFLE_LZMA:
        words = bitunshuffle_words(lzma.decompress(pose_payload), count)
        poses = words.view("<f8").reshape(count, 3, 4).copy()
    else:
        raise ValueError(f"unknown method tag: {tag}")
    return method, ids, poses


def _portable_reference_prediction(previous2: np.ndarray, previous1: np.ndarray) -> np.ndarray:
    """Independent scalar spelling of the normative portable IEEE-754 arithmetic."""
    cross = [[0.0 for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            acc = 0.0
            for k in range(3):
                acc = acc + (float(previous2[k, i]) * float(previous1[k, j]))
            cross[i][j] = acc
    output = np.empty((3, 4), dtype="<f8")
    for i in range(3):
        for j in range(3):
            acc = 0.0
            for k in range(3):
                acc = acc + (float(previous1[i, k]) * cross[k][j])
            output[i, j] = acc
        doubled = float(previous1[i, 3]) + float(previous1[i, 3])
        output[i, 3] = doubled - float(previous2[i, 3])
    return output


def decode_portable_reference(stream: bytes) -> tuple[str, np.ndarray, np.ndarray]:
    """Independent scalar reference decoder verifying portable-profile containers."""
    magic, count, tag, version, ids_length, pose_length = HEADER.unpack_from(stream)
    if magic != MAGIC or version != PORTABLE_VERSION or count == 0 or tag != METHODS.index(CANDIDATE):
        raise ValueError("not a portable-profile LiePack-LZMA container")
    if len(stream) != HEADER.size + ids_length + pose_length:
        raise ValueError("container length mismatch")
    ids = _decode_ids(stream[HEADER.size : HEADER.size + ids_length], count)
    payload = stream[HEADER.size + ids_length :]
    kf = min(2, count)
    kbytes = kf * 12 * 8
    poses = np.empty((count, 3, 4), dtype="<f8")
    poses[:kf] = np.frombuffer(payload[:kbytes], dtype="<f8").reshape(kf, 3, 4)
    res = field_byte_time_unshuffle(lzma.decompress(payload[kbytes:]), count - kf)
    for i in range(kf, count):
        pr = _portable_reference_prediction(poses[i - 2], poses[i - 1])
        w = np.bitwise_xor(pr.reshape(12).view("<u8"), res[i - kf])
        poses[i] = w.view("<f8").reshape(3, 4)
    return CANDIDATE, ids, poses


@dataclass(frozen=True)
class BlockDirectory:
    """In-memory directory supporting O(log M) temporal slice range queries."""
    min_ids: list[int]
    max_ids: list[int]
    blocks: list[bytes]


def encode_archive(
    ids: np.ndarray,
    poses: np.ndarray,
    *,
    block_size: int = 128,
    method: str = LIEPACK_LZMA,
    portable: bool = True,
) -> BlockDirectory:
    """Partition and encode a full trajectory into an indexed block directory."""
    min_ids: list[int] = []
    max_ids: list[int] = []
    blocks: list[bytes] = []
    for b_ids, b_poses in partition_pose_blocks(ids, poses, block_size=block_size):
        min_ids.append(int(b_ids[0]))
        max_ids.append(int(b_ids[-1]))
        blocks.append(encode(method, b_ids, b_poses, portable=portable))
    return BlockDirectory(min_ids=min_ids, max_ids=max_ids, blocks=blocks)


def query_time_range(directory: BlockDirectory, q_lo: int, q_hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Decode only the blocks intersecting [q_lo, q_hi] and return bit-exact poses."""
    if q_hi < q_lo or not directory.blocks:
        return np.empty(0, dtype="<i4"), np.empty((0, 3, 4), dtype="<f8")
    start = bisect.bisect_left(directory.max_ids, q_lo)
    end = bisect.bisect_right(directory.min_ids, q_hi)
    out_ids, out_poses = [], []
    for idx in range(start, end):
        _, b_ids, b_poses = decode(directory.blocks[idx])
        mask = (b_ids >= q_lo) & (b_ids <= q_hi)
        if np.any(mask):
            out_ids.append(b_ids[mask])
            out_poses.append(b_poses[mask])
    if not out_ids:
        return np.empty(0, dtype="<i4"), np.empty((0, 3, 4), dtype="<f8")
    return np.concatenate(out_ids), np.concatenate(out_poses, axis=0)
