"""Render the v3-safe / v3-full projection report (internal) from the stratified check and
the frozen v3 summary. The fresh blinded 600 is the only reported precision."""
import json
import sys
from pathlib import Path

stratified, freeze_summary, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
chosen_rule = sys.argv[4] if len(sys.argv) > 4 else "base"
strat = json.loads(stratified.read_text())
frozen = json.loads(freeze_summary.read_text())


def pct(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


lines = ["# match-expand-v3 projection report (internal; development labels, in-sample)", ""]
for rule_name, rule in strat["rules"].items():
    marker = " (chosen)" if rule_name == chosen_rule else ""
    lines += [f"## Rule `{rule_name}`{marker}", "", "| set | accepted regions | unlabelled-strata regions | projected bad (Wilson sum) | implied precision (range) |", "|---|---:|---:|---:|---|"]
    for set_name, value in rule["sets"].items():
        low, high = value["implied_precision_range"]
        lines.append(
            f"| {set_name} | {value['accepted_regions']:,} | {value['accepted_regions_in_strata_without_labels']:,} | "
            f"{value['projected_bad']} ({value['projected_bad_wilson95_stratum_sum'][0]}–{value['projected_bad_wilson95_stratum_sum'][1]}) | "
            f"{pct(value['implied_precision'])} ({pct(low)}–{pct(high)}) |"
        )
    lines += ["", "| stratum | labelled bad | labelled good | leak | over-rejection | bad/accepted (labelled) | Wilson 95% | run accepted | projected bad |", "|---|---:|---:|---|---|---|---|---:|---:|"]
    for key, value in rule["strata"].items():
        n, d, rate, low, high = value["contamination_among_accepted"]
        lines.append(
            f"| {key} | {value['labelled_bad']} | {value['labelled_good']} | {value['leak']} | {value['over_rejection']} | "
            f"{n}/{d} | {pct(low)}–{pct(high)} | {value['run_regions_accepted']:,} | {value['projected_bad_accepted']} |"
        )
    lines.append("")
for set_name in ("v3_full", "v3_safe"):
    sets = frozen["sets"][set_name]
    lines += [f"## {set_name} counts", "", "| format / side | mappings | boards | photo visual groups | new boards not in v2 |", "|---|---:|---:|---:|---:|"]
    total = sets["total"]
    lines.append(f"| **total** | {total['mappings']:,} | {total['boards_normalized_objects']:,} | {total['photo_visual_identity_groups']:,} | {total['new_boards_not_in_v2']:,} |")
    for key, value in sets["by_format_side"].items():
        lines.append(f"| {key} | {value['mappings']:,} | {value['boards_normalized_objects']:,} | {value['photo_visual_identity_groups']:,} | {value['new_boards_not_in_v2']:,} |")
    lines.append("")
output.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
