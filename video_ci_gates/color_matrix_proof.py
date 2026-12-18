"""Self-proving BT.709 vs BT.601 color matrix verifier for rendered MP4s.

Catches washed-out / green-shifted uploads caused by FFmpeg matrix tag mismatches:
decodes sampled frames under BOTH BT.709 and BT.601 and compares against source RGB
on matrix-sensitive pixels (high red/green/blue saturation delta between 709 and 601).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, asdict
from typing import List, Tuple
import numpy as np
from PIL import Image


@dataclass
class ColorProofResult:
    passed: bool
    err_bt709: float
    err_bt601: float
    separation_ratio: float
    sensitive_pixels: int
    detail: str


def _decode_frame_with_matrix(mp4_path: str, timestamp_s: float, in_matrix: str, w: int, h: int) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{timestamp_s:.6f}",
            "-i",
            mp4_path,
            "-frames:v",
            "1",
            "-vf",
            f"scale={w}:{h}:in_color_matrix={in_matrix}:in_range=tv",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).astype(np.float32)


def prove_bt709_against_sources(
    mp4_path: str,
    samples: List[Tuple[float, str]],
    min_separation: float = 2.0,
    max_709_err: float = 4.0,
    sensitivity_thresh: float = 3.0,
) -> ColorProofResult:
    """Compare encoded MP4 frames against known reference PNG/RGB frames."""
    sum_709 = 0.0
    sum_601 = 0.0
    total_px = 0

    for ts, ref_img_path in samples:
        ref = np.asarray(Image.open(ref_img_path).convert("RGB"), dtype=np.float32)
        h, w, _ = ref.shape
        dec_709 = _decode_frame_with_matrix(mp4_path, ts, "bt709", w, h)
        dec_601 = _decode_frame_with_matrix(mp4_path, ts, "bt601", w, h)

        # Select only pixels where BT.709 and BT.601 materially disagree
        matrix_delta = np.mean(np.abs(dec_709 - dec_601), axis=2)
        mask = matrix_delta >= sensitivity_thresh
        count = int(mask.sum())
        if count == 0:
            continue
        e709 = np.mean(np.abs(dec_709 - ref), axis=2)[mask]
        e601 = np.mean(np.abs(dec_601 - ref), axis=2)[mask]
        sum_709 += float(e709.sum())
        sum_601 += float(e601.sum())
        total_px += count

    if total_px == 0:
        return ColorProofResult(
            passed=False,
            err_bt709=0.0,
            err_bt601=0.0,
            separation_ratio=0.0,
            sensitive_pixels=0,
            detail="No matrix-sensitive saturated pixels found in sampled frames",
        )

    err_709 = sum_709 / total_px
    err_601 = sum_601 / total_px
    ratio = err_601 / max(err_709, 1e-6)
    ok = (err_709 <= max_709_err) and (ratio >= min_separation)
    return ColorProofResult(
        passed=ok,
        err_bt709=round(err_709, 3),
        err_bt601=round(err_601, 3),
        separation_ratio=round(ratio, 2),
        sensitive_pixels=total_px,
        detail=f"BT.709 err={err_709:.2f} vs BT.601 err={err_601:.2f} ({ratio:.1f}x separation on {total_px:,} px)",
    )


def check_container_bt709_tags(mp4_path: str) -> dict:
    """Quick standalone check verifying container color metadata is explicitly BT.709."""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=color_range,color_space,color_primaries,color_transfer",
            "-of",
            "default=noprint_wrappers=1",
            mp4_path,
        ],
        text=True,
    )
    tags = dict(line.split("=", 1) for line in out.strip().splitlines() if "=" in line)
    ok = tags.get("color_space") == "bt709" and tags.get("color_primaries") == "bt709" and tags.get("color_transfer") == "bt709"
    return {"passed": ok, "tags": tags}
