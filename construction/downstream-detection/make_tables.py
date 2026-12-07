#!/usr/bin/env python3
"""Render the frozen `score.py final` summary as Markdown tables (no computation)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
arms = summary["arms"]
METRICS = [
    ("ap50", "AP50"),
    ("ap30", "AP30"),
    ("centre_r_at_p80", "centre-hit R@P0.80"),
    ("centre_ap", "centre-hit AP"),
    ("iou30_r_at_p80", "R@P0.80 IoU0.30"),
    ("iou50_r_at_p80", "R@P0.80 IoU0.50"),
]


def pct(v):
    return f"{100 * v:.1f}"


def ci(c):
    return f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"


def per_arm(section, title):
    s = summary["sets"][section]
    print(f"\n### {title}\n")
    print("| arm | " + " | ".join(label for _, label in METRICS) + " |")
    print("|---|" + "---:|" * len(METRICS))
    for arm in arms:
        p, c = s["point"][arm], s["bootstrap"]["per_arm_ci"][arm]
        cells = [f"{pct(p[m])} ({pct(c[m][0])}–{pct(c[m][1])})" for m, _ in METRICS]
        print(f"| {arm} | " + " | ".join(cells) + " |")
    print("\nDifferences (percentage points; point estimate, paired board-bootstrap 95% CI):\n")
    print("| comparison | " + " | ".join(label for _, label in METRICS) + " |")
    print("|---|" + "---:|" * len(METRICS))
    for key, diff in s["bootstrap"]["differences"].items():
        point = s["point_differences"][key]
        cells = [f"{100 * point[m]:+.1f} {ci(diff[m]['ci95'])}" for m, _ in METRICS]
        print(f"| {key} | " + " | ".join(cells) + " |")


per_arm("primary_T", "Primary T (47 photos, 1,622 truths)")
print("\nDecision:", json.dumps(summary["sets"]["primary_T"]["decision"]))
print("\nOperating thresholds (IoU0.30 R@P0.80 on T):", json.dumps(summary["sets"]["primary_T"]["operating_threshold_iou30_p80"]))
print("\nRecall by size at the operating point [hits, total]:")
for arm, row in summary["sets"]["primary_T"]["recall_by_size_at_operating_point_iou30"].items():
    print(f"- {arm}: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in row.items()))
print("\nRecall by class (train36, >=30 truths) at the operating point:")
for arm, row in summary["sets"]["primary_T"]["recall_by_class_train36_at_operating_point_iou30"].items():
    print(f"- {arm}: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in row.items()))
a = summary["sets"]["anchors_devtest"]
print(f"\n### Dev-test anchors ({a['photos']} photos, {a['truths']} anchors; recall at each arm's T threshold)\n")
print("| arm | recall IoU0.30 | recall IoU0.50 | centre-hit recall |")
print("|---|---:|---:|---:|")
for arm in arms:
    p, c = a["point"][arm], a["ci95"][arm]
    print(f"| {arm} | " + " | ".join(f"{pct(p[k])} ({pct(c[k][0])}–{pct(c[k][1])})" for k in ("iou30", "iou50", "centre")) + " |")
for key, d in a["differences"].items():
    print(f"- {key}: " + ", ".join(f"{k} {100 * v['point']:+.1f} {ci(v['ci95'])}" for k, v in d.items()))
per_arm("fpic_test", "FPIC test control (16 boards, 63 images, 18,859 truths)")
print("\nFPIC non-degradation (B0-A0 AP50 lower CI >= -2 pts):", summary["sets"]["fpic_test"]["fpic_non_degradation_B0_vs_A0"])
