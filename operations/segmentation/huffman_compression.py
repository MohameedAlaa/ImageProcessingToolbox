# ============================================================
# PIXELLAB OPERATION: IMAGE COMPRESSION WORKBENCH (HUFFMAN LOSSLESS + QUANTIZATION DEMO)
# SEARCH TAG: PX:SEGMENTATION:HUFFMAN_COMPRESSION
# ORIGINAL SOURCE: Lecture W12 (Huffman Coding, Compression Metrics: Lavg, CR, RMSE, PSNR)
# PURPOSE: Real deterministic Huffman encoder/decoder, binary artifact, and metrics.
# ============================================================
"""Image Compression Workbench: Real Huffman Lossless Encoding/Decoding (Lecture W12).

Implements:
- Histogram & symbol probability calculation.
- Deterministic Huffman tree construction and prefix-free codebook generation.
- Actual binary bitstream serialization with header metadata and CRC32 integrity check.
- Actual binary decoder with corrupt-stream validation and exact pixel reconstruction.
- Exact Lecture W12 metrics:
    - ``L_avg = sum(p_i * len(code_i))``
    - ``CR_theoretical = 8 / L_avg`` (for an 8-bit source)
    - ``CR_actual = original_bytes / compressed_artifact_bytes``
    - ``RMSE = sqrt(mean((I - I_reconstructed)^2))``
    - ``PSNR = 20 * log10(255 / RMSE)`` (``inf`` when ``RMSE == 0``)
- Exact Lecture W12 Huffman example preset:
    counts ``{10: 36, 50: 90, 75: 54, 100: 270, 180: 90, 200: 360}``
    yielding ``L_avg = 2.2 bits/symbol`` and ``CR_theoretical ≈ 3.6364``.
- Clearly labeled optional **Educational Quantization Extension** (uniform pre-quantization
  followed by Huffman coding) to demonstrate non-zero RMSE and finite PSNR without
  misrepresenting it as a lecture-specified Huffman lossy algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import struct
import zlib
from typing import Any

import numpy as np

from core.validation import ensure_grayscale, validate_image

MAGIC_HEADER: bytes = b"PXHF"
FORMAT_VERSION: int = 1
MODE_LOSSLESS_HUFFMAN: str = "lossless_huffman"
MODE_QUANTIZATION_EXT: str = "quantization_extension"
VALID_MODES: tuple[str, ...] = (MODE_LOSSLESS_HUFFMAN, MODE_QUANTIZATION_EXT)

# Exact Lecture W12 numerical Huffman example (900 total symbols)
LECTURE_HUFFMAN_COUNTS: dict[int, int] = {
    10: 36,
    50: 90,
    75: 54,
    100: 270,
    180: 90,
    200: 360,
}


@dataclass(frozen=True)
class _HuffNode:
    symbol: int | None
    left: _HuffNode | None = None
    right: _HuffNode | None = None


def build_huffman_tree(counts: dict[int, int]) -> tuple[_HuffNode, dict[int, str]]:
    """Build a deterministic Huffman tree and prefix-free codebook from symbol counts."""
    valid_items = sorted(
        ((int(sym), int(cnt)) for sym, cnt in counts.items() if int(cnt) > 0),
        key=lambda kv: kv[0],
    )
    if not valid_items:
        raise ValueError("Cannot build Huffman tree from empty symbol counts.")

    if len(valid_items) == 1:
        sym = valid_items[0][0]
        root = _HuffNode(symbol=sym)
        return root, {sym: "0"}

    # Heap entries: (freq, min_symbol, tie_counter, node)
    heap: list[tuple[int, int, int, _HuffNode]] = []
    counter = 0
    for sym, cnt in valid_items:
        heapq.heappush(heap, (cnt, sym, counter, _HuffNode(symbol=sym)))
        counter += 1

    while len(heap) > 1:
        freq_a, min_a, _, node_a = heapq.heappop(heap)
        freq_b, min_b, _, node_b = heapq.heappop(heap)
        merged = _HuffNode(symbol=None, left=node_a, right=node_b)
        heapq.heappush(heap, (freq_a + freq_b, min(min_a, min_b), counter, merged))
        counter += 1

    root = heap[0][3]
    codebook: dict[int, str] = {}

    def _walk(node: _HuffNode, prefix: str) -> None:
        if node.symbol is not None:
            codebook[node.symbol] = prefix
            return
        assert node.left is not None and node.right is not None
        _walk(node.left, prefix + "0")
        _walk(node.right, prefix + "1")

    _walk(root, "")
    return root, codebook


def compute_average_code_length(counts: dict[int, int], codebook: dict[int, str]) -> float:
    """Compute ``L_avg = sum(p_i * len(code_i))`` in bits/symbol."""
    total = sum(int(c) for c in counts.values() if int(c) > 0)
    if total <= 0:
        raise ValueError("Total symbol count must be positive.")
    return float(
        sum((int(cnt) / float(total)) * len(codebook[int(sym)]) for sym, cnt in counts.items() if int(cnt) > 0)
    )


def compute_quality_metrics(
    original: np.ndarray,
    reconstructed: np.ndarray,
    max_intensity: float = 255.0,
) -> dict[str, Any]:
    """Compute exact RMSE and PSNR between ``original`` and ``reconstructed``."""
    if original.shape != reconstructed.shape:
        raise ValueError(
            f"Shape mismatch for metrics: {original.shape} vs {reconstructed.shape}."
        )
    diff = original.astype(np.float64) - reconstructed.astype(np.float64)
    mse = float(np.mean(diff * diff))
    rmse = float(math.sqrt(mse))
    if rmse == 0.0:
        psnr = math.inf
        identical = True
    else:
        psnr = float(20.0 * math.log10(float(max_intensity) / rmse))
        identical = False
    return {
        "mse": mse,
        "rmse": rmse,
        "psnr": psnr,
        "identical": identical,
    }


def _pack_bits(bitstring: str) -> tuple[bytes, int]:
    """Pack a '0'/'1' string into big-endian bytes and return ``(packed_bytes, pad_bits)``."""
    pad_bits = (8 - (len(bitstring) % 8)) % 8
    padded = bitstring + ("0" * pad_bits)
    if not padded:
        return b"", 0
    return int(padded, 2).to_bytes(len(padded) // 8, byteorder="big"), pad_bits


def encode_huffman(image: np.ndarray) -> dict[str, Any]:
    """Encode an 8-bit grayscale (or 3/4-ch converted grayscale) image into a real Huffman bitstream.

    Binary artifact layout (big-endian):
        - 4B magic ``b"PXHF"``
        - 1B version (``1``)
        - 4B height (uint32)
        - 4B width (uint32)
        - 1B channels (uint8, always 1 for 2D grayscale)
        - 1B pad_bits (uint8, 0..7)
        - 2B num_symbols (uint16, 1..256)
        - num_symbols * (1B symbol + 4B count)
        - 4B bitstream_byte_len (uint32)
        - bitstream_bytes
        - 4B CRC32 over all preceding bytes
    """
    validate_image(image)
    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    rows, cols = gray_u8.shape

    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.int64)
    counts = {sym: int(hist[sym]) for sym in range(256) if hist[sym] > 0}
    total_pixels = int(gray_u8.size)
    probabilities = {sym: float(cnt / total_pixels) for sym, cnt in counts.items()}

    _, codebook = build_huffman_tree(counts)
    l_avg = compute_average_code_length(counts, codebook)
    cr_theoretical = 8.0 / l_avg

    # Build actual encoded bitstream
    flat = gray_u8.ravel().tolist()
    bitstring = "".join(codebook[px] for px in flat)
    packed_bits, pad_bits = _pack_bits(bitstring)

    # Serialize metadata + bitstream + CRC32
    header = struct.pack(
        ">4sBIIBBH",
        MAGIC_HEADER,
        FORMAT_VERSION,
        rows,
        cols,
        1,
        pad_bits,
        len(counts),
    )
    table_chunks = [struct.pack(">BI", sym, cnt) for sym, cnt in sorted(counts.items())]
    body = header + b"".join(table_chunks) + struct.pack(">I", len(packed_bits)) + packed_bits
    crc = zlib.crc32(body) & 0xFFFFFFFF
    artifact = body + struct.pack(">I", crc)

    original_bytes = int(gray_u8.nbytes)
    compressed_bytes = len(artifact)
    cr_actual = float(original_bytes / compressed_bytes) if compressed_bytes > 0 else 0.0

    return {
        "artifact": artifact,
        "gray_image": gray_u8,
        "counts": counts,
        "probabilities": probabilities,
        "codebook": codebook,
        "l_avg": l_avg,
        "cr_theoretical": cr_theoretical,
        "cr_actual": cr_actual,
        "original_bytes": original_bytes,
        "compressed_bytes": compressed_bytes,
        "bitstream_bits": len(bitstring),
        "pad_bits": pad_bits,
    }


def decode_huffman(artifact: bytes) -> np.ndarray:
    """Validate and decode a ``PXHF`` Huffman binary artifact back to the exact 2D ``uint8`` image."""
    if not isinstance(artifact, (bytes, bytearray)):
        raise TypeError("Huffman artifact must be bytes.")
    data = bytes(artifact)
    min_len = 17 + 4 + 4  # fixed header + bitstream len + crc
    if len(data) < min_len:
        raise ValueError("Corrupt Huffman stream: payload is too short.")

    # Verify CRC32 first
    stored_crc = struct.unpack(">I", data[-4:])[0]
    computed_crc = zlib.crc32(data[:-4]) & 0xFFFFFFFF
    if stored_crc != computed_crc:
        raise ValueError(
            f"Corrupt Huffman stream: CRC32 mismatch (expected {stored_crc:#010x}, got {computed_crc:#010x})."
        )

    magic, version, rows, cols, channels, pad_bits, num_symbols = struct.unpack(
        ">4sBIIBBH", data[:17]
    )
    if magic != MAGIC_HEADER:
        raise ValueError(f"Corrupt Huffman stream: invalid magic header {magic!r}.")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported Huffman stream version: {version}.")
    if rows == 0 or cols == 0 or channels != 1:
        raise ValueError(f"Corrupt Huffman stream: invalid dimensions ({rows}, {cols}, {channels}).")
    if pad_bits > 7:
        raise ValueError(f"Corrupt Huffman stream: invalid pad_bits={pad_bits}.")
    if num_symbols < 1 or num_symbols > 256:
        raise ValueError(f"Corrupt Huffman stream: invalid num_symbols={num_symbols}.")

    offset = 17
    table_end = offset + num_symbols * 5
    if table_end + 4 > len(data) - 4:
        raise ValueError("Corrupt Huffman stream: truncated frequency table.")

    counts: dict[int, int] = {}
    for _ in range(num_symbols):
        sym, cnt = struct.unpack(">BI", data[offset : offset + 5])
        offset += 5
        if cnt == 0 or sym in counts:
            raise ValueError("Corrupt Huffman stream: invalid or duplicate frequency entry.")
        counts[sym] = cnt

    total_expected = rows * cols
    if sum(counts.values()) != total_expected:
        raise ValueError(
            f"Corrupt Huffman stream: symbol count sum {sum(counts.values())} != {total_expected} pixels."
        )

    bitstream_len = struct.unpack(">I", data[offset : offset + 4])[0]
    offset += 4
    if offset + bitstream_len != len(data) - 4:
        raise ValueError("Corrupt Huffman stream: bitstream length does not match payload size.")

    packed_bits = data[offset : offset + bitstream_len]
    root, _ = build_huffman_tree(counts)

    # Single-symbol fast path
    if root.symbol is not None:
        total_bits = bitstream_len * 8 - pad_bits
        if total_bits != total_expected:
            raise ValueError("Corrupt Huffman stream: single-symbol bit count mismatch.")
        return np.full((rows, cols), root.symbol, dtype=np.uint8)

    total_bits = bitstream_len * 8 - pad_bits
    if total_bits <= 0:
        raise ValueError("Corrupt Huffman stream: empty bitstream.")

    decoded: list[int] = []
    node = root
    bits_read = 0
    for byte in packed_bits:
        for shift in range(7, -1, -1):
            if bits_read >= total_bits:
                break
            bit = (byte >> shift) & 1
            node = node.right if bit else node.left  # type: ignore[assignment]
            if node is None:
                raise ValueError("Corrupt Huffman stream: invalid prefix code traversal.")
            bits_read += 1
            if node.symbol is not None:
                decoded.append(node.symbol)
                node = root

    if node is not root:
        raise ValueError("Corrupt Huffman stream: trailing incomplete prefix code.")
    if len(decoded) != total_expected:
        raise ValueError(
            f"Corrupt Huffman stream: decoded {len(decoded)} pixels, expected {total_expected}."
        )

    return np.array(decoded, dtype=np.uint8).reshape((rows, cols))


def run_lecture_huffman_example() -> dict[str, Any]:
    """Verify the exact Lecture W12 Huffman example (counts 10:36..200:360 -> Lavg=2.2, CR≈3.636)."""
    # Build deterministic 30x30 (900-pixel) synthetic image matching the exact lecture counts
    pixels: list[int] = []
    for sym, cnt in sorted(LECTURE_HUFFMAN_COUNTS.items()):
        pixels.extend([sym] * cnt)
    img = np.array(pixels, dtype=np.uint8).reshape((30, 30))
    encoded = encode_huffman(img)
    decoded = decode_huffman(encoded["artifact"])
    metrics = compute_quality_metrics(img, decoded)
    return {
        "image": img,
        "reconstructed": decoded,
        "counts": encoded["counts"],
        "probabilities": encoded["probabilities"],
        "codebook": encoded["codebook"],
        "l_avg": encoded["l_avg"],
        "cr_theoretical": encoded["cr_theoretical"],
        "cr_actual": encoded["cr_actual"],
        "original_bytes": encoded["original_bytes"],
        "compressed_bytes": encoded["compressed_bytes"],
        "metrics": metrics,
    }


def apply_detailed(
    image: np.ndarray,
    mode: str = MODE_LOSSLESS_HUFFMAN,
    quantization_step: int = 16,
) -> dict[str, Any]:
    """Run Huffman Lossless Compression/Decompression (or optional Educational Quantization Extension)."""
    validate_image(image)
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported compression mode {mode!r}; expected one of {VALID_MODES}.")
    if isinstance(quantization_step, bool) or not isinstance(quantization_step, (int, np.integer)):
        raise TypeError("quantization_step must be an integer.")
    q_step = int(quantization_step)
    if not (2 <= q_step <= 64):
        raise ValueError(f"quantization_step must be between 2 and 64, got {q_step}.")

    gray = ensure_grayscale(image)
    orig_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    if mode == MODE_LOSSLESS_HUFFMAN:
        working_u8 = orig_u8
    else:
        # Clearly labeled optional educational quantization extension (not lecture-specified Huffman lossy)
        working_u8 = np.clip(
            np.floor(orig_u8.astype(np.float64) / q_step) * q_step + (q_step // 2),
            0,
            255,
        ).astype(np.uint8)

    encoded = encode_huffman(working_u8)
    reconstructed = decode_huffman(encoded["artifact"])
    metrics = compute_quality_metrics(orig_u8, reconstructed)

    return {
        "output_image": reconstructed,
        "original_gray": orig_u8,
        "artifact": encoded["artifact"],
        "mode": mode,
        "quantization_step": q_step if mode == MODE_QUANTIZATION_EXT else None,
        "counts": encoded["counts"],
        "probabilities": encoded["probabilities"],
        "codebook": encoded["codebook"],
        "l_avg": encoded["l_avg"],
        "cr_theoretical": encoded["cr_theoretical"],
        "cr_actual": encoded["cr_actual"],
        "original_bytes": encoded["original_bytes"],
        "compressed_bytes": encoded["compressed_bytes"],
        "bitstream_bits": encoded["bitstream_bits"],
        "rmse": metrics["rmse"],
        "psnr": metrics["psnr"],
        "identical": metrics["identical"],
    }


def apply(
    image: np.ndarray,
    mode: str = MODE_LOSSLESS_HUFFMAN,
    quantization_step: int = 16,
) -> np.ndarray:
    """Compress and reconstruct ``image`` via real Huffman coding and return the reconstructed ``uint8`` image."""
    return apply_detailed(
        image,
        mode=mode,
        quantization_step=quantization_step,
    )["output_image"]
