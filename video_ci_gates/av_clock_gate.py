"""Deterministic stream timeline, frozen-frame, and +-1 frame adversarial clock gate.

Inspects any rendered MP4 with ffprobe + ffmpeg:
  1. Stream parity  : video vs audio duration delta (ms), codec/resolution/fps check
  2. Timeline clock : strict PTS monotonicity, constant frame delta, zero drops/dupes
  3. Frame liveness : flags frozen/dead segments (>= min_frozen_sec consecutive static frames)
  4. Adversarial +-1f cut-edge control: verifies decoded Y-plane luma jumps align to
     expected cut frames at --offset 0 and alarm when intentionally shifted by --offset +-1
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class GateCheckResult:
    name: str
    passed: bool
    detail: str


def _run_json(cmd: List[str]) -> dict:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def check_stream_parity(mp4_path: str, max_av_delta_ms: float = 50.0) -> Tuple[GateCheckResult, dict]:
    info = _run_json(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            mp4_path,
        ]
    )
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        return GateCheckResult("stream_parity", False, "No video stream found"), {}

    v_dur = float(v_stream.get("duration") or info["format"]["duration"])
    num, den = (int(x) for x in v_stream["r_frame_rate"].split("/"))
    fps = num / float(den)
    meta = {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "fps": fps,
        "video_duration_s": v_dur,
        "pix_fmt": v_stream.get("pix_fmt"),
        "color_space": v_stream.get("color_space", "unknown"),
    }
    if a_stream is None:
        return (
            GateCheckResult(
                "stream_parity",
                True,
                f"{meta['width']}x{meta['height']}@{fps:.2f}fps ({v_dur:.3f}s, video-only)",
            ),
            meta,
        )

    a_dur = float(a_stream.get("duration") or v_dur)
    delta_ms = abs(v_dur - a_dur) * 1000.0
    meta["audio_duration_s"] = a_dur
    meta["av_delta_ms"] = delta_ms
    ok = delta_ms <= max_av_delta_ms
    return (
        GateCheckResult(
            "stream_parity",
            ok,
            f"{meta['width']}x{meta['height']}@{fps:.2f}fps | V={v_dur:.3f}s A={a_dur:.3f}s | delta={delta_ms:.1f}ms (max {max_av_delta_ms:.0f}ms)",
        ),
        meta,
    )


def check_frame_timestamps(mp4_path: str, fps: float, jitter_tol_ms: float = 2.0) -> GateCheckResult:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            mp4_path,
        ],
        text=True,
    )
    pts = sorted(float(line.strip()) for line in out.splitlines() if line.strip() and line.strip() != "N/A")
    if len(pts) < 2:
        return GateCheckResult("timeline_clock", False, f"Insufficient packets: {len(pts)}")
    expected_dt_ms = 1000.0 / fps
    dts_ms = np.diff(pts) * 1000.0
    bad = int(np.sum(np.abs(dts_ms - expected_dt_ms) > jitter_tol_ms))
    first_pts_ms = pts[0] * 1000.0
    ok = (bad == 0) and (abs(first_pts_ms) <= expected_dt_ms)
    return GateCheckResult(
        "timeline_clock",
        ok,
        f"{len(pts)} frames | first_pts={first_pts_ms:.1f}ms | dt min/max={dts_ms.min():.2f}/{dts_ms.max():.2f}ms | anomalous={bad}",
    )


def check_frozen_frames(
    mp4_path: str,
    fps: float,
    min_frozen_sec: float = 0.5,
    static_thresh: float = 0.35,
    probe_w: int = 320,
    probe_h: int = 180,
) -> GateCheckResult:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            mp4_path,
            "-vf",
            f"scale={probe_w}:{probe_h}:flags=fast_bilinear,format=gray",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ]
    )
    frame_bytes = probe_w * probe_h
    n_frames = len(raw) // frame_bytes
    if n_frames < 2:
        return GateCheckResult("frame_liveness", False, "Too few decoded frames")
    frames = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, frame_bytes)
    diffs = np.mean(np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)), axis=1)

    min_run = max(2, int(round(min_frozen_sec * fps)))
    frozen_segments: List[Tuple[int, int]] = []
    run_start: Optional[int] = None
    for idx, d in enumerate(diffs):
        if d < static_thresh:
            if run_start is None:
                run_start = idx
        else:
            if run_start is not None and (idx - run_start) >= min_run:
                frozen_segments.append((run_start, idx))
            run_start = None
    if run_start is not None and (len(diffs) - run_start) >= min_run:
        frozen_segments.append((run_start, len(diffs)))

    ok = len(frozen_segments) == 0
    return GateCheckResult(
        "frame_liveness",
        ok,
        f"decoded {n_frames} frames | median_diff={float(np.median(diffs)):.3f} | frozen_segments(>={min_frozen_sec}s)={len(frozen_segments)}",
    )


def check_cut_clock_edges(
    mp4_path: str,
    expected_cut_frames: List[int],
    offset: int = 0,
    window_radius: int = 2,
    min_jump_ratio: float = 3.0,
    probe_w: int = 320,
    probe_h: int = 180,
) -> GateCheckResult:
    """Adversarial +-1 frame cut-edge test.

    At offset=0, true hard cuts should peak exactly at frame `c`.
    At offset=+1 or -1 (negative control), the gate MUST alarm (passed=False).
    """
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            mp4_path,
            "-vf",
            f"scale={probe_w}:{probe_h}:flags=fast_bilinear,format=gray",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ]
    )
    frame_bytes = probe_w * probe_h
    n_frames = len(raw) // frame_bytes
    frames = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, frame_bytes)

    failed = 0
    checked = 0
    for cut_f in expected_cut_frames:
        nom = cut_f + offset
        if nom - window_radius < 1 or nom + window_radius >= n_frames:
            continue
        checked += 1
        win_diffs = []
        for f in range(nom - window_radius, nom + window_radius + 1):
            d = float(np.mean(np.abs(frames[f].astype(np.float32) - frames[f - 1].astype(np.float32))))
            win_diffs.append((f, d))
        nom_d = next(d for f, d in win_diffs if f == nom)
        other_max = max(d for f, d in win_diffs if f != nom)
        if nom_d < max(5.0, other_max * min_jump_ratio):
            failed += 1

    ok = checked > 0 and failed == 0
    return GateCheckResult(
        f"cut_clock(offset={offset:+d})",
        ok,
        f"checked={checked} | passed={checked - failed} | alarmed={failed}",
    )


def audit_video(mp4_path: str, expected_cuts: Optional[List[int]] = None, min_frozen_sec: float = 0.5) -> dict:
    parity, meta = check_stream_parity(mp4_path)
    results = [parity]
    if meta:
        results.append(check_frame_timestamps(mp4_path, meta["fps"]))
        results.append(check_frozen_frames(mp4_path, meta["fps"], min_frozen_sec=min_frozen_sec))
        if expected_cuts:
            results.append(check_cut_clock_edges(mp4_path, expected_cuts, offset=0))
            neg = check_cut_clock_edges(mp4_path, expected_cuts, offset=1)
            # Negative control PASSES only if shifting +1 frame triggers an alarm!
            results.append(
                GateCheckResult(
                    "negative_control(+1f_must_alarm)",
                    not neg.passed,
                    f"offset=+1f alarmed as expected ({neg.detail})" if not neg.passed else f"FALSE NEGATIVE: {neg.detail}",
                )
            )
    all_pass = all(r.passed for r in results)
    return {
        "file": mp4_path,
        "meta": meta,
        "all_pass": all_pass,
        "checks": [asdict(r) for r in results],
    }
