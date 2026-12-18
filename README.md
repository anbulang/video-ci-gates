# `video-ci-gates`

**Deterministic CI/CD QA gates for AI-generated & procedural video pipelines (Remotion, Manim, Python, Blender, FFmpeg).**

> Stop eyeballing thumbnails. Any coding agent that renders video will happily tell you *"looks great"* while shipping overlapping labels, missing-glyph tofu boxes, 1-frame A/V splice drift, frozen scenes, or wrong BT.601/BT.709 color matrices.

---

**18-second visual walkthrough of all 4 gates running:** [Watch on X (@anbulang)](https://x.com/anbulang/status/2133936145042186309)

## Why I Built This

While building an autonomous 1080p@30fps procedural math film (**24,870 frames, 13m49s, 64 parallel render chunks**), we hit a brutal silent failure: our first build verified on-screen numbers using the **same** code path that rendered them (`1 - 2^(1-s)` real-part bug), shipping HUD values that were off by **2x–5x** without a single warning.

So we replaced visual spot-checks with **4 mechanical CI gates** that return exit code `1` whenever anything silently breaks:

| Gate | Module | What It Catches Automatically |
| :--- | :--- | :--- |
| **1. 4px Ink-Collision Probe** | `ink_probe.py` | Occlusion-aware (`alpha >= 150`) 4px ink map flagging **6 hard layout bugs** before full 1080p render: text-on-text overlap (`>2%`), shape covering text (`>6%`), opaque line piercing label center, frame edge clipping, subtitle-zone intrusion (`y > H-230`), and missing-glyph tofu boxes. |
| **2. Stream & Timeline Clock** | `av_clock_gate.py` | Video/audio duration drift (ms), PTS monotonicity (`PTS=0`, constant `dt`, zero gaps/dupes), and frozen/dead segments (`>= 0.5s` static frames). |
| **3. `±1 Frame` Adversarial Cut Clock** | `av_clock_gate.py` | Verifies decoded Y-plane luma jumps land on the exact expected cut frames (`--offset 0` PASS) **and** runs an adversarial negative control (`--offset +1` MUST alarm, catching 1-frame splice/subtitle clock drift with 0 false negatives). |
| **4. Self-Proving Color Matrix** | `color_matrix_proof.py` | Decodes sampled frames under **both** `BT.709` and `BT.601` against source RGB on saturated pixels and requires `err_601 / err_709 >= 2.0x` (in our production film: `1.82` vs `7.38` = **4.1x separation**), catching washed-out FFmpeg color shifts before upload. |

---

## Quick Start

Requirements: Python 3.9+, `ffmpeg` / `ffprobe` on `PATH`, `numpy`, `pillow`.

```bash
pip install -e .
```

### 1. Audit any rendered MP4 (CI exit code `0` on pass, `1` on fail)

```bash
python3 -m video_ci_gates audit path/to/output.mp4 --min-frozen-sec 0.5
```

With adversarial `±1 frame` cut-clock verification (pass expected hard-cut frame indices):

```bash
python3 -m video_ci_gates audit path/to/output.mp4 --cuts 68,102,294
```

Example output:
```text
=== video-ci-gates audit: exp001_post1_blender_omni_v2v.mp4 ===
  [PASS] stream_parity                    1920x1080@24.00fps | V=15.833s A=15.833s | delta=0.0ms (max 50ms)
  [PASS] timeline_clock                   380 frames | first_pts=0.0ms | dt min/max=41.67/41.67ms | anomalous=0
  [PASS] frame_liveness                   decoded 380 frames | median_diff=2.418 | frozen_segments(>=0.5s)=0
  [PASS] cut_clock(offset=+0)             checked=3 | passed=3 | alarmed=0
  [PASS] negative_control(+1f_must_alarm) offset=+1f alarmed as expected (checked=3 | passed=0 | alarmed=3)
  [PASS] bt709_container_tags             {'color_range': 'tv', 'color_space': 'bt709', 'color_transfer': 'bt709', 'color_primaries': 'bt709'}
VERIFY_RESULT: ALL_PASS
```

### 2. Run the 4px Ink-Collision Layout Probe Demo

```bash
python3 -m video_ci_gates ink-demo --out-png layout_diag.png
```

### 3. Self-Proving BT.709 Color Matrix Check (Python API)

```python
from video_ci_gates.color_matrix_proof import prove_bt709_against_sources

res = prove_bt709_against_sources(
    "render.mp4",
    samples=[(1.5, "ref_frame_1.5s.png"), (12.0, "ref_frame_12.0s.png")],
)
assert res.passed, res.detail
print(res.detail)
```

---

## Design Principles for Agentic Video Harnesses

1. **Never verify with the same code path** — Cross-check rendered numbers, frame clocks, and color matrices using independent decoders/algorithms.
2. **Every gate needs a negative control** — If shifting your timeline by `+1 frame` doesn't make your clock check fail loudly, your gate is theater.
3. **Fail before full render** — Run `InkCollisionProbe` on sampled frames (e.g., 2 fps) before spending GPU/CPU hours on a 1080p encode.

---

## Author

Built by **Chaucer ([@anbulang](https://x.com/anbulang))** — documenting real autonomous AI video, Blender 4.2 + MCP, Gemini Omni V2V, and multi-agent engineering pipelines (side-by-side benchmarks & postmortems, zero hype).
