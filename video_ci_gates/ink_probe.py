"""Occlusion-aware 4px ink-collision layout probe for programmatic & AI video frames.

Catches 6 hard layout failures BEFORE committing to a full 1080p render:
  1. TEXT_OVERLAP       : Later text overlaps earlier text (> 2% of smaller stroke area)
  2. SHAPE_COVER_TEXT   : Opaque vector/shape covers earlier text (> 6% of text strokes)
  3. LINE_PIERCE_TEXT   : Opaque line/curve passes through the center of a text label
  4. EDGE_CLIP          : Visible text clipped by canvas boundary
  5. SUBTITLE_INTRUSION : Scene text enters reserved bottom subtitle band (y > H - sub_h)
  6. MISSING_GLYPH      : Unrenderable characters (tofu boxes) caught via font mask check
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class LayerEvent:
    kind: str  # "text" | "shape" | "line"
    label: str
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1) in full-res coords
    mask: np.ndarray  # downsampled boolean ink mask on (GH, GW)
    opaque_mask: np.ndarray  # downsampled boolean mask where alpha >= opaque_alpha
    alpha_max: int


@dataclass
class LayoutAlarm:
    code: str
    severity: str  # "HARD" | "WARN"
    layer: str
    detail: str
    bbox: Tuple[int, int, int, int]


class InkCollisionProbe:
    """Tracks composited layers on a 4px grid with occlusion accumulation."""

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        grid_px: int = 4,
        subtitle_band_px: int = 230,
        opaque_alpha: int = 150,
        visible_min_alpha: int = 64,
    ) -> None:
        self.w = width
        self.h = height
        self.ds = grid_px
        self.gw = width // grid_px
        self.gh = height // grid_px
        self.sub_y = height - subtitle_band_px
        self.opaque_alpha = opaque_alpha
        self.visible_min_alpha = visible_min_alpha
        self.events: List[LayerEvent] = []

    def _downsample_alpha(self, rgba: Image.Image) -> np.ndarray:
        alpha = np.asarray(rgba.split()[-1], dtype=np.uint8)
        # Max-pool into (gh, gw) blocks so thin 1-2px strokes are never lost
        h_trim = self.gh * self.ds
        w_trim = self.gw * self.ds
        blocks = alpha[:h_trim, :w_trim].reshape(self.gh, self.ds, self.gw, self.ds)
        return blocks.max(axis=(1, 3))

    def record_layer(
        self,
        kind: str,
        label: str,
        layer_rgba: Image.Image,
        bbox: Tuple[int, int, int, int] | None = None,
    ) -> None:
        if layer_rgba.size != (self.w, self.h):
            raise ValueError(f"Expected layer size {(self.w, self.h)}, got {layer_rgba.size}")
        ds_alpha = self._downsample_alpha(layer_rgba)
        ink = ds_alpha >= self.visible_min_alpha
        opaque = ds_alpha >= self.opaque_alpha
        if bbox is None:
            ys, xs = np.nonzero(ink)
            if len(xs) == 0:
                bbox = (0, 0, 0, 0)
            else:
                bbox = (
                    int(xs.min() * self.ds),
                    int(ys.min() * self.ds),
                    int((xs.max() + 1) * self.ds),
                    int((ys.max() + 1) * self.ds),
                )
        self.events.append(
            LayerEvent(
                kind=kind,
                label=label,
                bbox=bbox,
                mask=ink,
                opaque_mask=opaque,
                alpha_max=int(ds_alpha.max()) if ds_alpha.size else 0,
            )
        )

    @staticmethod
    def has_missing_glyph(text: str, font: ImageFont.FreeTypeFont) -> List[str]:
        """Heuristic check for characters that render identically to U+FFFD/.notdef."""
        missing: List[str] = []
        try:
            notdef = np.asarray(font.getmask("\ufffd"), dtype=np.uint8)
            notdef_shape = font.getmask("\ufffd").size
        except Exception:
            return missing
        for ch in set(text):
            if ch.isspace():
                continue
            try:
                m = font.getmask(ch)
                if m.size == (0, 0):
                    missing.append(ch)
                elif m.size == notdef_shape and np.array_equal(np.asarray(m, dtype=np.uint8), notdef):
                    missing.append(ch)
            except Exception:
                missing.append(ch)
        return missing

    def check(self) -> List[LayoutAlarm]:
        alarms: List[LayoutAlarm] = []
        n = len(self.events)
        # Precompute reverse occlusion: pixels covered by later opaque shapes/cards
        covered_after: List[np.ndarray] = [np.zeros((self.gh, self.gw), dtype=bool) for _ in range(n)]
        acc = np.zeros((self.gh, self.gw), dtype=bool)
        for i in range(n - 1, -1, -1):
            covered_after[i] = acc.copy()
            if self.events[i].kind == "shape":
                acc |= self.events[i].opaque_mask

        for i, ev in enumerate(self.events):
            if ev.alpha_max < self.visible_min_alpha:
                continue
            vis_mask = ev.mask & (~covered_after[i])
            vis_area = int(vis_mask.sum())
            if vis_area == 0:
                continue

            if ev.kind == "text":
                x0, y0, x1, y1 = ev.bbox
                # 4. Frame edge clipping
                if x0 <= 2 or y0 <= 2 or x1 >= self.w - 2 or y1 >= self.h - 2:
                    alarms.append(
                        LayoutAlarm(
                            code="EDGE_CLIP",
                            severity="HARD",
                            layer=ev.label,
                            detail=f"Text bbox {ev.bbox} touches/clips {self.w}x{self.h} edge",
                            bbox=ev.bbox,
                        )
                    )
                # 5. Subtitle safe-zone intrusion
                if y1 > self.sub_y:
                    alarms.append(
                        LayoutAlarm(
                            code="SUBTITLE_INTRUSION",
                            severity="HARD",
                            layer=ev.label,
                            detail=f"Text bottom y={y1} enters subtitle band (y > {self.sub_y})",
                            bbox=ev.bbox,
                        )
                    )

                # Check against earlier layers (text overlap & solid line piercing text)
                for j in range(i):
                    prev = self.events[j]
                    prev_vis = prev.mask & (~covered_after[i])
                    if prev.kind == "text":
                        overlap = int((vis_mask & prev_vis).sum())
                        denom = max(1, min(vis_area, int(prev_vis.sum())))
                        ratio = overlap / denom
                        if ratio > 0.02:
                            alarms.append(
                                LayoutAlarm(
                                    code="TEXT_OVERLAP",
                                    severity="HARD",
                                    layer=f"{ev.label} <-> {prev.label}",
                                    detail=f"Text stroke overlap {ratio*100:.1f}% (> 2.0% limit)",
                                    bbox=ev.bbox,
                                )
                            )
                    elif prev.kind == "line":
                        # Check whether earlier solid line passes through interior of text bbox
                        gx0, gy0 = max(0, x0 // self.ds), max(0, y0 // self.ds)
                        gx1, gy1 = min(self.gw, (x1 + self.ds - 1) // self.ds), min(self.gh, (y1 + self.ds - 1) // self.ds)
                        mid_y0 = gy0 + max(1, (gy1 - gy0) // 4)
                        mid_y1 = gy1 - max(1, (gy1 - gy0) // 4)
                        if mid_y1 > mid_y0 and gx1 > gx0:
                            pierce = int(prev.opaque_mask[mid_y0:mid_y1, gx0:gx1].sum())
                            if pierce >= 3:
                                alarms.append(
                                    LayoutAlarm(
                                        code="LINE_PIERCE_TEXT",
                                        severity="HARD",
                                        layer=f"{ev.label} pierced by {prev.label}",
                                        detail=f"Opaque line crosses middle band of label ({pierce} grid cells)",
                                        bbox=ev.bbox,
                                    )
                                )

            elif ev.kind == "shape":
                # 2. Later opaque shape covering earlier text (> 6%)
                for j in range(i):
                    prev = self.events[j]
                    if prev.kind != "text":
                        continue
                    prev_area = max(1, int(prev.mask.sum()))
                    covered = int((prev.mask & ev.opaque_mask).sum())
                    ratio = covered / prev_area
                    if ratio > 0.06:
                        alarms.append(
                            LayoutAlarm(
                                code="SHAPE_COVER_TEXT",
                                severity="HARD",
                                layer=f"{ev.label} covers {prev.label}",
                                detail=f"Opaque shape covers {ratio*100:.1f}% of text strokes (> 6.0% limit)",
                                bbox=prev.bbox,
                            )
                        )
        return alarms


def run_synthetic_demo(out_png: str | None = None) -> dict:
    """Demonstrates catching 3 hard layout defects on a synthetic 1080p frame."""
    w, h = 1920, 1080
    probe = InkCollisionProbe(width=w, height=h)
    font = ImageFont.load_default()

    # Layer 1: Curve line across y=400
    l1 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(l1)
    d1.line([(120, 400), (1600, 400)], fill=(96, 165, 250, 255), width=6)
    probe.record_layer("line", "sine_curve", l1)

    # Layer 2: Label A at (200, 180)
    l2 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(l2)
    d2.rectangle([200, 180, 520, 220], fill=(255, 255, 255, 255))
    probe.record_layer("text", "title_label", l2, bbox=(200, 180, 520, 220))

    # Layer 3: Overlapping Label B at (260, 195) -> triggers TEXT_OVERLAP
    l3 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d3 = ImageDraw.Draw(l3)
    d3.rectangle([260, 195, 580, 235], fill=(255, 255, 255, 255))
    probe.record_layer("text", "subtitle_label", l3, bbox=(260, 195, 580, 235))

    # Layer 4: Label pierced by sine_curve at y=385..415 -> triggers LINE_PIERCE_TEXT
    l4 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d4 = ImageDraw.Draw(l4)
    d4.rectangle([700, 380, 1020, 420], fill=(255, 255, 255, 255))
    probe.record_layer("text", "curve_label", l4, bbox=(700, 380, 1020, 420))

    # Layer 5: Label intruding into bottom 230px subtitle band -> triggers SUBTITLE_INTRUSION
    l5 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d5 = ImageDraw.Draw(l5)
    d5.rectangle([800, 880, 1120, 920], fill=(255, 255, 255, 255))
    probe.record_layer("text", "footer_metric", l5, bbox=(800, 880, 1120, 920))

    alarms = probe.check()
    if out_png:
        canvas = Image.new("RGBA", (w, h), (12, 16, 24, 255))
        for lay in (l1, l2, l3, l4, l5):
            canvas = Image.alpha_composite(canvas, lay)
        draw = ImageDraw.Draw(canvas)
        draw.line([(0, probe.sub_y), (w, probe.sub_y)], fill=(251, 191, 36, 255), width=2)
        for a in alarms:
            draw.rectangle(a.bbox, outline=(248, 113, 113, 255), width=4)
            draw.text((a.bbox[0], max(4, a.bbox[1] - 18)), a.code, font=font, fill=(248, 113, 113, 255))
        canvas.convert("RGB").save(out_png)
    return {"alarms": [asdict(a) for a in alarms], "count": len(alarms)}
