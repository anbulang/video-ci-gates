"""CLI entrypoint for video-ci-gates."""

from __future__ import annotations

import argparse
import json
import sys
from .av_clock_gate import audit_video
from .color_matrix_proof import check_container_bt709_tags
from .ink_probe import run_synthetic_demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="video-ci-gates",
        description="Deterministic CI/CD QA gates for AI & procedural video pipelines.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Run stream parity, timeline clock, frozen-frame, and BT.709 tag gates.")
    p_audit.add_argument("mp4", help="Path to rendered MP4 file")
    p_audit.add_argument("--cuts", default="", help="Comma-separated expected cut frame indices for +-1f adversarial check")
    p_audit.add_argument("--min-frozen-sec", type=float, default=0.5, help="Minimum frozen duration in seconds to fail")
    p_audit.add_argument("--json", action="store_true", help="Emit JSON output")

    p_demo = sub.add_parser("ink-demo", help="Run synthetic 4px ink-collision layout probe demo.")
    p_demo.add_argument("--out-png", default="", help="Optional path to save annotated diagnostic PNG")

    args = parser.parse_args(argv)

    if args.cmd == "audit":
        cuts = [int(x.strip()) for x in args.cuts.split(",") if x.strip()] if args.cuts else None
        res = audit_video(args.mp4, expected_cuts=cuts, min_frozen_sec=args.min_frozen_sec)
        bt = check_container_bt709_tags(args.mp4)
        res["bt709_tags"] = bt
        res["all_pass"] = res["all_pass"] and bt["passed"]
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"=== video-ci-gates audit: {args.mp4} ===")
            for chk in res["checks"]:
                tag = "PASS" if chk["passed"] else "FAIL"
                print(f"  [{tag}] {chk['name']:32s} {chk['detail']}")
            btag = "PASS" if bt["passed"] else "FAIL"
            print(f"  [{btag}] {'bt709_container_tags':32s} {bt['tags']}")
            print("VERIFY_RESULT:", "ALL_PASS" if res["all_pass"] else "FAILED")
        return 0 if res["all_pass"] else 1

    if args.cmd == "ink-demo":
        res = run_synthetic_demo(out_png=args.out_png or None)
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
