"""Build data/evaluation/v3/ for the v3 accepted set's precision evaluation.

    python build_eval_v3.py <cohort_root> <accepted_mappings.parquet> <output_root>
        [--final-labels <final adjudicated labels parquet>] [--summary <adjudication summary.json>]

Outputs (with schema-version metadata, no reviewer identities):
  data/evaluation/v3/precision_sampling_frame.parquet   frame after exclusion: strata (format x side),
      stratum size/quota, inclusion probability, selected, in_v3_safe, plus relation_id (release key)
  data/evaluation/v3/precision_final_labels.parquet      final adjudicated labels; rater slots anonymous
  data/evaluation/v3/precision_summary.json              counts and v3-safe precision (Wilson 95%)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_labels import add_metadata  # noqa: E402

RATER_SLOTS = {"label_im334_v3_eval_r1": "rater_a_label", "label_paper_reviewer_b": "rater_b_label",
               "label_paper_reviewer_c": "rater_c_label", "reviewer_1_label": "rater_a_label", "reviewer_2_label": "rater_b_label",
               "reviewer_3_label": "rater_c_label", "reviewer1_label": "rater_a_label",
               "reviewer2_label": "rater_b_label", "reviewer3_label": "rater_c_label"}
IDENTITY_COLUMNS = ("reviewer_id", "reviewer", "reviewer_ids", "decision_id", "created_at", "roma_gpu_model")
RATER_NAMES = {"im334_v3_eval_r1": "rater_a", "paper_reviewer_b": "rater_b", "paper_reviewer_c": "rater_c"}


def anonymize(value):
    if isinstance(value, dict):
        return {anonymize(k): anonymize(v) for k, v in value.items() if k != "by_roma_gpu_model"}
    if isinstance(value, list):
        return [anonymize(v) for v in value]
    if isinstance(value, str):
        for name, slot in RATER_NAMES.items():
            value = value.replace(name, slot)
    return value


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("accepted", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--final-labels", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None, help="result.json of the evaluation (anonymized in)")
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print("no-op")
        return
    staging = args.output.with_name(args.output.name + ".partial")
    out = staging / "data" / "evaluation" / "v3"
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"create view acc as select mapping_id v3_mapping_id, relation_id, pair_id from '{args.accepted}'")
    # labels may be keyed by v3 mapping_id; frame rows carry both
    con.execute(f"""
        copy (select f.*, a.relation_id from '{args.cohort}/sampling_frame.parquet' f
              left join acc a on a.pair_id = f.pair_id order by f.pair_id)
        to '{out}/precision_sampling_frame.parquet' (format parquet, compression zstd)
    """)
    add_metadata(out / "precision_sampling_frame.parquet", "evaluation/v3/precision_sampling_frame",
                 "v3 precision evaluation frame after exclusion of previously labelled/near-duplicate subjects: "
                 "strata (format x side), inclusion probabilities, selected, in_v3_safe.")
    summary = {"schema_version": "boards-in-the-wild.eval-v3/v1",
               "cohort_success_sha256": hashlib.sha256((args.cohort / "success.json").read_bytes()).hexdigest(),
               "frame_rows": pq.ParquetFile(out / "precision_sampling_frame.parquet").metadata.num_rows}
    if args.final_labels is not None:
        labels = pq.read_table(args.final_labels)
        keep = [c for c in labels.column_names if c not in IDENTITY_COLUMNS]
        labels = labels.select(keep).rename_columns([RATER_SLOTS.get(c, c) for c in keep])
        frame = {r["pair_id"]: r for r in pq.read_table(out / "precision_sampling_frame.parquet").to_pylist()}
        rows = labels.to_pylist()
        for r in rows:
            f = frame.get(r.get("pair_id"), {})
            r["relation_id"] = f.get("relation_id")
            r["in_v3_safe"] = f.get("in_v3_safe")
            r["inclusion_probability"] = f.get("inclusion_probability")
        pq.write_table(pa.Table.from_pylist(rows), out / "precision_final_labels.parquet", compression="zstd")
        add_metadata(out / "precision_final_labels.parquet", "evaluation/v3/precision_final_labels",
                     "Final adjudicated labels of the 600-mapping v3 precision sample (anonymous rater slots), "
                     "with the v3-safe subset flag.")
        good_col = "strict_good" if "strict_good" in rows[0] else None
        if good_col:
            for subset, pred in (("v3_full_sample", lambda r: True), ("v3_safe_subsample", lambda r: r["in_v3_safe"])):
                sel = [r for r in rows if pred(r)]
                k = sum(bool(r[good_col]) for r in sel)
                lo, hi = wilson(k, len(sel))
                summary[subset] = {"valid": k, "n": len(sel), "precision": k / len(sel) if sel else None,
                                   "wilson95": [lo, hi]}
        if args.summary is not None:
            summary["result_sha256"] = hashlib.sha256(args.summary.read_bytes()).hexdigest()
            summary["result"] = anonymize(json.loads(args.summary.read_text()))
        leftover = [c for c in pq.read_schema(out / "precision_final_labels.parquet").names
                    if any(n in c for n in RATER_NAMES) or c in IDENTITY_COLUMNS]
        if leftover or any(n in json.dumps(summary) for n in RATER_NAMES):
            raise SystemExit(f"reviewer identity would be published: {leftover}")
    (out / "precision_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (staging / "success.json").write_text(json.dumps(summary, indent=1) + "\n")
    staging.rename(args.output)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
