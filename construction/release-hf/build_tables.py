"""Build the Boards-in-the-Wild Hugging Face release tables (one command, receipt-bound).

    python build_tables.py <output_root> [--accepted <accepted_mappings.parquet>]
        [--accepted-receipt <success.json>] [--transforms <transforms.parquet>]

Inputs are the checksummed Pierson copies staged by stage_inputs.py plus the named
Pierson run products listed in INPUT_FILES; every input's SHA-256 is recorded in
manifest.json. The accepted-mapping table is a parameter so that a later accepted set
(e.g. v3) is a one-command rebuild. Output is written to <output_root>.partial and
renamed on success; a completed output is a no-op.

All photo coordinates are in the EXIF-oriented display frame
(``matcher_cv2_imread_color_exif_applied/v1``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rights import RULE_VERSION, group_flags, license_observations  # noqa: E402

RELEASE = "boards-in-the-wild"
RELEASE_VERSION = "1.0.0"
TABLE_SCHEMA = "boards-in-the-wild.table/v1"
PHOTO_FRAME = "matcher_cv2_imread_color_exif_applied/v1"
RUNS = Path("/data/ecad-corpus-runs")
IN = RUNS / "release-hf-v1-inputs"
IN_RIGHTS = RUNS / "release-hf-v1-inputs-rights"
IN_CATALOG = RUNS / "release-hf-v1-inputs-catalog" / "catalog"
IN_EVAL = RUNS / "release-hf-v1-inputs-eval"
IN_DECISIONS = RUNS / "release-hf-v1-inputs-decisions"
SOURCE_METADATA = RUNS / "paper-cr-inputs-v1" / "source_metadata"
FROZEN = RUNS / "match-expand-v3-frozen-inputs-v1"
UMP = FROZEN / "unified_match_pipeline_v1"
DEFAULT_ACCEPTED = UMP / "stage7_accepted_mappings_v2" / "accepted_mappings.parquet"
DEFAULT_ACCEPTED_RECEIPT = UMP / "stage7_accepted_mappings_v2" / "success.json"
OBJECTS = UMP / "subject_snapshot_v2" / "objects.parquet"
DESIGN_METRICS = FROZEN / "paper_figures_v1" / "corpus_characterization_accepted_relations_v2" / "design_metrics.parquet"
EXIF = RUNS / "match-expand-v3-exif-census-v1" / "photo_orientation.parquet"
EXIF_RECEIPT = RUNS / "match-expand-v3-exif-census-v1" / "success.json"
STAGING = RUNS / "match-expand-v3-staging-v1" / "staging_manifest.parquet"
PHOTO_DIMS = RUNS / "release-hf-v1-photo-dims" / "photo_dims.parquet"
PHOTO_URLS_DEFAULT = RUNS / "release-hf-v1-photo-urls-v2" / "photo_urls.parquet"
SEED = IN / "seed_plan_v2"
EVAL_V1 = UMP / "stage7_paper_evaluation_v1"
FINAL_ADJ = UMP / "stage7_paper_final_adjudication_v1"
MULTIBOARD = UMP / "stage7_multiboard_candidate_evaluation_v1"

SPLIT_TABLE_DEFAULT = RUNS / "stage8-paper-development-split-v2-byteclosure-v1" / "development_split.parquet"
SPLIT_NAMES = {"development_train": "train", "development_validation": "validation",
               "development_test": "test"}
SPLIT_SALT = "stage8-development-split/v1:"  # seed_plan_v2 planner._development_split
# absolute cluster paths (not repository-relative paths that merely contain "tmp/"),
# cluster hostnames, user names and credential-looking tokens
ABSOLUTE = re.compile(
    r"(?:^|[\s\"'(=,\[])/(?:share|home|tmp|scratch|var/folders)/"
    r"|\b(?:cpu-node-a|cpu-node-b|gpu-node-\d+|login-node-\d+|cpu-node-\d+)\b"
    r"|\.(?:tech|coecis)\.cornell\.edu|\bim334\b|\bpug-im334\b"
    r"|\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,})"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def family_split(family_id: str) -> str:
    bucket = int(hashlib.sha256((SPLIT_SALT + family_id).encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else ("validation" if bucket < 90 else "test")


def iso_ns(value) -> str | None:
    if value is None:
        return None
    return dt.datetime.fromtimestamp(value / 1e9, tz=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Writer:
    def __init__(self, root: Path, provenance: dict):
        self.root = root
        self.tables: dict[str, dict] = {}
        self.provenance = provenance

    def write(self, name: str, table: pa.Table, description: str, key: str | None = None):
        path = self.root / "data" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        if key is not None:
            values = table.column(key).to_pylist()
            if len(values) != len(set(values)):
                raise ValueError(f"{name}: duplicate {key}")
            table = table.take(pa.array(sorted(range(len(values)), key=lambda i: values[i])))
        metadata = {
            b"boards_in_the_wild.release": f"{RELEASE}/{RELEASE_VERSION}".encode(),
            b"boards_in_the_wild.table": name.encode(),
            b"boards_in_the_wild.schema_version": f"{TABLE_SCHEMA}:{name}".encode(),
            b"boards_in_the_wild.description": description.encode(),
            b"boards_in_the_wild.photo_coordinate_frame": PHOTO_FRAME.encode(),
        }
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
        pq.write_table(table, path, compression="zstd")
        self.tables[name] = {
            "path": f"data/{name}.parquet",
            "rows": table.num_rows,
            "columns": table.column_names,
            "description": description,
            "schema_version": f"{TABLE_SCHEMA}:{name}",
        }
        print(f"  {name}: {table.num_rows} rows", flush=True)


def arrow(rows: list[dict], schema: pa.Schema | None = None) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=schema)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--accepted", type=Path, default=DEFAULT_ACCEPTED)
    parser.add_argument("--accepted-receipt", type=Path, default=DEFAULT_ACCEPTED_RECEIPT)
    parser.add_argument("--accepted-set-id", default="paper-accepted-mappings/v2")
    parser.add_argument("--accepted-filter", default=None,
                        help="boolean column selecting the released subset (v3: in_v3_safe)")
    parser.add_argument("--transforms", type=Path, default=None,
                        help="stage8 transforms.parquet (board-mm -> render/photo)")
    parser.add_argument("--transforms-receipt", type=Path, default=None)
    parser.add_argument("--photo-urls", type=Path, default=PHOTO_URLS_DEFAULT)
    parser.add_argument("--split-table", type=Path, default=SPLIT_TABLE_DEFAULT,
                        help="single split source shared with the nominal COCO (stage8-paper)")
    args = parser.parse_args()
    if (args.output / "success.json").is_file():
        print(f"no-op: {args.output} complete")
        return
    staging = args.output.with_name(args.output.name + ".partial")
    if staging.exists():
        raise SystemExit(f"remove stale {staging} first")
    staging.mkdir(parents=True)
    con = duckdb.connect()
    con.execute("set threads to 8")
    W = Writer(staging, {})

    # ------------------------------------------------------------------ rights
    obs = license_observations(IN, IN_RIGHTS, SOURCE_METADATA)
    gflags = group_flags(obs)
    nc_groups = sorted(g for g, v in gflags.items() if v["noncommercial"])
    con.execute("create table nc_groups as select unnest(?::varchar[]) g", [nc_groups])
    con.execute(f"create view cand_dec as select * from '{IN}/rights_decisions_submission_v2/candidate_rights_decisions.parquet'")
    con.execute(f"create view asset_dec as select * from '{IN}/rights_decisions_submission_v2/asset_rights_decisions.parquet'")

    def dclass(alias: str) -> str:
        return f"""
        case when {alias}.distribution_mode = 'mirror_raw' and {alias}.mirror_tier = 'license_or_terms_governed'
                  and not list_has_any({alias}.project_group_ids, (select list(g) from nc_groups))
             then 'mirrored' else 'reference_only' end"""

    def rreason(alias: str) -> str:
        return f"""
        case when {alias}.distribution_mode = 'mirror_raw' and {alias}.mirror_tier = 'license_or_terms_governed'
                  and not list_has_any({alias}.project_group_ids, (select list(g) from nc_groups)) then null
             when {alias}.mirror_tier = 'restricted_verbatim_noncommercial' then 'ti_restricted_noncommercial_terms'
             when {alias}.distribution_mode = 'mirror_raw' then 'noncommercial_license_evidence'
             else 'no_accepted_redistribution_evidence' end"""

    group_expr = {g: sorted(v["expressions"]) for g, v in gflags.items()}
    group_sa = {g for g, v in gflags.items() if v["share_alike"]}

    def expressions(groups) -> list[str]:
        return sorted({e for g in groups or [] for e in group_expr.get(g, [])})

    W.write(
        "license_observations",
        arrow(obs),
        "Recorded license/terms evidence per project group (one row per group, evidence reason, "
        "expression) behind the frozen submission rights decisions.",
        key="observation_id",
    )

    # ------------------------------------------------------------------ sources
    sources = con.execute(f"select * from '{SOURCE_METADATA}/sources.parquet'").fetchall()
    cols = [d[0] for d in con.description]
    source_rows = []
    for row in sources:
        rec = dict(zip(cols, row))
        meta = json.loads(rec["metadata_json"] or "{}")
        lic = meta.get("license") or {}
        retrieved = meta.get("scraped_at") or meta.get("extracted_at")
        source_rows.append({
            "source_id": rec["source_id"],
            "source_name": rec["native_source_id"],
            "terms_text": lic.get("text"),
            "terms_url": lic.get("url"),
            "terms_spdx": lic.get("spdx"),
            "metadata_retrieved_at": retrieved,
        })
    W.write("sources", arrow(source_rows), "The 25 acquisition sources with their recorded site terms.",
            key="source_id")
    source_name = {r["source_id"]: r["source_name"] for r in source_rows}

    # ------------------------------------------------------------------ candidates
    con.execute(f"create view census as select * from '{IN}/offline_census_v3/candidate_offline_census.parquet'")
    con.execute(f"create view locator as select * from '{IN}/offline_census_v3/raw_asset_locator_census.parquet'")
    con.execute(f"create view plan_cand as select * from '{IN}/plan-ecad-accepted-v2/board_candidates.parquet'")
    con.execute(f"create view plan_raw as select * from '{IN}/plan-ecad-accepted-v2/raw_assets.parquet'")
    con.execute(f"create view obj as select * from '{OBJECTS}'")
    con.execute(
        "create table obj_by_loc as select loc, min(normalized_object_id) normalized_object_id "
        "from (select normalized_object_id, unnest(file_location_ids) loc from obj) group by loc"
    )
    cand = con.execute(f"""
        select d.file_location_id candidate_id, r.content_sha256, r.size_bytes, p.relative_path,
               p.probable_format, d.primary_source, p.source_record_ids, d.project_group_ids,
               p.effective_status normalization_status, p.effective_reason_code normalization_reason,
               p.normalized_sha256, o.normalized_object_id,
               d.distribution_mode frozen_distribution_mode, d.mirror_tier frozen_mirror_tier,
               d.evidence_reasons frozen_evidence_reasons, d.decision_id frozen_decision_id,
               {dclass('d')} distribution_class, {rreason('d')} reference_reason,
               l.locator_mode, l.locator_value, l.repository, l.repository_path, l.default_branch,
               l.source_package_url, l.member_path_status, r.mtime_ns
        from cand_dec d
        join plan_cand p using (file_location_id)
        join plan_raw r using (file_location_id)
        left join locator l using (file_location_id)
        left join obj_by_loc o on o.loc = d.file_location_id
    """).fetchall()
    cols = [d[0] for d in con.description]
    cand_rows = []
    for row in cand:
        rec = dict(zip(cols, row))
        mtime = rec.pop("mtime_ns")
        rec["file_mtime_utc"] = iso_ns(mtime)
        rec["license_expressions"] = expressions(rec["project_group_ids"])
        rec["share_alike"] = any(g in group_sa for g in rec["project_group_ids"] or [])
        rec["mirror_path"] = (
            f"mirror/raw/{rec['content_sha256'][:2]}/{rec['content_sha256']}"
            if rec["distribution_class"] == "mirrored" else None
        )
        rec["retrieval_recipe"] = rec.pop("locator_mode")
        cand_rows.append(rec)
    W.write("board_candidates", arrow(cand_rows),
            "22,774 CAD board-file candidates with license class, mirror flag and retrieval recipe.",
            key="candidate_id")
    cand_class = {r["candidate_id"]: r["distribution_class"] for r in cand_rows}

    # ------------------------------------------------------------------ cad files (raw assets)
    raw = con.execute(f"""
        select a.file_location_id file_id, a.content_sha256, a.size_bytes, r.relative_path,
               a.asset_role, r.roles claim_roles, a.board_candidate, r.source_record_ids,
               a.project_group_ids, r.mtime_ns, {dclass('a')} distribution_class,
               {rreason('a')} reference_reason, a.decision_id frozen_decision_id,
               l.locator_mode retrieval_recipe, l.locator_value, l.repository, l.repository_path,
               l.default_branch, l.source_package_url, l.member_path_status
        from asset_dec a join plan_raw r using (file_location_id)
        left join locator l using (file_location_id)
    """).fetchall()
    cols = [d[0] for d in con.description]
    raw_rows = []
    for row in raw:
        rec = dict(zip(cols, row))
        rec["file_mtime_utc"] = iso_ns(rec.pop("mtime_ns"))
        rel = rec["relative_path"]
        rec["archive_member_path_hint"] = (
            rel.split("/", 3)[3] if rec["retrieval_recipe"] == "package_member" and rel.count("/") >= 3
            and rel.split("/")[1] == "extracted" else None
        )
        rec["license_expressions"] = expressions(rec["project_group_ids"])
        rec["share_alike"] = any(g in group_sa for g in rec["project_group_ids"] or [])
        rec["mirror_path"] = (
            f"mirror/raw/{rec['content_sha256'][:2]}/{rec['content_sha256']}"
            if rec["distribution_class"] == "mirrored" else None
        )
        raw_rows.append(rec)
    W.write("cad_files", arrow(raw_rows),
            "144,247 release-scoped raw CAD/project file locations: hash, size, license class, "
            "mirror path (mirrored) or retrieval recipe (reference-only).", key="file_id")

    # ------------------------------------------------------------------ project groups
    pg = con.execute(f"""
        select project_group_id, source_record_count, board_candidate_relations, raw_asset_relations
        from '{IN}/plan-ecad-accepted-v2/project_groups.parquet'
    """).fetchall()
    grp_class = defaultdict(set)
    for r in cand_rows:
        for g in r["project_group_ids"] or []:
            grp_class[g].add(r["distribution_class"])
    reasons = dict(con.execute(
        f"select project_group_id, evidence_reasons from '{IN}/rights_research_v6/project_group_rights_research.parquet'"
    ).fetchall())
    pg_rows = [{
        "project_group_id": g, "source_record_count": n_rec, "board_candidate_count": n_c,
        "raw_asset_count": n_r,
        "distribution_class": ("mirrored" if grp_class[g] == {"mirrored"} else
                               "reference_only" if grp_class[g] <= {"reference_only"} else "mixed"),
        "frozen_evidence_reasons": reasons.get(g, []),
        "license_expressions": group_expr.get(g, []),
        "noncommercial_evidence": g in set(nc_groups),
        "share_alike": g in group_sa,
    } for g, n_rec, n_c, n_r in pg]
    W.write("project_groups", arrow(pg_rows), "11,098 project groups (source-record closures).",
            key="project_group_id")

    # ------------------------------------------------------------------ normalized objects
    nobj = con.execute(f"""
        select o.normalized_object_id, o.normalization_version_id, o.normalized_sha256,
               o.normalized_size_bytes, o.source_kind, o.alias_count, o.raw_content_sha256s,
               o.file_location_ids candidate_ids, o.source_record_ids, o.project_group_ids,
               o.probable_formats, o.outline_status, o.region_status,
               o.registration_render_policy, o.registration_render_eligible,
               m.source_group, m.source_format, m.footprint_count, m.pad_count,
               m.component_category, m.copper_layer_count, m.copper_layer_category, m.area_mm2,
               m.area_category, m.passive_sizes, m.normalized_parse_status, m.geometry_status
        from obj o left join '{DESIGN_METRICS}' m using (normalized_object_id)
    """).fetchall()
    cols = [d[0] for d in con.description]
    nobj_rows = []
    mirrored_objects = set()
    cand_groups = {r["candidate_id"]: r["project_group_ids"] or [] for r in cand_rows}
    for row in nobj:
        rec = dict(zip(cols, row))
        classes = {cand_class.get(c) for c in rec["candidate_ids"]}
        mirrored = "mirrored" in classes
        mirror_cands = [c for c in rec["candidate_ids"] if cand_class.get(c) == "mirrored"]
        groups = (sorted({g for c in mirror_cands for g in cand_groups[c]}) if mirrored
                  else rec["project_group_ids"])
        rec["distribution_class"] = "mirrored" if mirrored else "reference_only"
        rec["license_expressions"] = expressions(groups)
        rec["share_alike"] = any(g in group_sa for g in groups or [])
        rec["license_scope"] = (
            "normalized file and full geometry follow the source CAD license(s) listed"
            if mirrored else "not distributed; rebuild from the retrieved source file"
        )
        rec["mirror_path"] = (
            f"mirror/normalized/{rec['normalized_sha256'][:2]}/{rec['normalized_sha256']}.kicad_pcb"
            if mirrored else None
        )
        if mirrored:
            mirrored_objects.add(rec["normalized_object_id"])
        nobj_rows.append(rec)
    W.write("normalized_objects", arrow(nobj_rows),
            "14,024 normalized KiCad board objects with provenance links, design metrics and "
            "distribution class (mirrored if any alias board candidate is mirrored).",
            key="normalized_object_id")

    # ------------------------------------------------------------------ photos
    con.execute(f"create view acc as select * from '{args.accepted}'"
                + (f" where {args.accepted_filter}" if args.accepted_filter else ""))
    photo = con.execute(f"""
        select s.key photo_id, s.sha256, s.size_bytes, e.suffix,
               d.raw_width, d.raw_height, d.pil_format, e.exif_orientation, e.frames_differ,
               e.raw_to_matcher_transform raw_to_display_transform, e.applied_shape, e.raw_shape,
               u.source_id, u.source_record_ids, u.direct_url, u.direct_url_kind, u.url_check,
               u.url_checked_at, u.url_recovery_method, u.page_url, u.derived_from_url,
               u.derived_from_page
        from '{STAGING}' s
        join '{EXIF}' e on e.photo_file_location_id = s.key
        left join '{PHOTO_DIMS}' d on d.photo_file_location_id = s.key
        left join '{args.photo_urls}' u on u.photo_id = s.key
        where s.kind = 'photo'
    """).fetchall()
    cols = [d[0] for d in con.description]
    accepted_photos = {r[0] for r in con.execute("select distinct photo_file_location_id from acc").fetchall()}
    photo_rows = []
    photo_frame = {}
    for row in photo:
        rec = dict(zip(cols, row))
        applied = rec.pop("applied_shape")
        raw_shape = rec.pop("raw_shape")
        if applied:  # decoded (orientation != 1): numpy (height, width)
            rec["height"], rec["width"] = applied[0], applied[1]
            if raw_shape:
                rec["raw_height"], rec["raw_width"] = raw_shape[0], raw_shape[1]
        else:
            rec["width"], rec["height"] = rec["raw_width"], rec["raw_height"]
        rec["exif_orientation"] = rec["exif_orientation"]
        rec["frames_differ"] = bool(rec["frames_differ"])
        rec["coordinate_frame"] = PHOTO_FRAME
        rec["in_accepted_mapping"] = rec["photo_id"] in accepted_photos
        rec["hosted"] = False
        photo_frame[rec["photo_id"]] = (rec["width"], rec["height"], rec["exif_orientation"])
        photo_rows.append(rec)
    W.write("photos", arrow(photo_rows),
            "76,247 candidate photographs (links only; no photo bytes hosted): SHA-256, size, "
            "display-frame width/height, EXIF orientation, source URL/page, verification.",
            key="photo_id")

    # ------------------------------------------------------------------ mappings
    rmeta = {}
    for sha, path in con.execute(
        f"select sha256, dest_path from '{STAGING}' where kind = 'render_meta' and sha256 in "
        f"(select render_meta_sha256 from acc)"
    ).fetchall():
        rmeta[sha] = json.loads(Path(path).read_text())
    split_cols = pq.read_schema(args.split_table).names
    extension = "extension_case" if "extension_case" in split_cols else "'unchanged'"
    split_table = {}
    for rid, fam, split, rule, case in con.execute(
        f"select relation_id, leakage_family_id, development_split, split_rule_id, {extension} "
        f"from '{args.split_table}'"
    ).fetchall():
        split_table[rid] = (fam, SPLIT_NAMES[split], rule, case)
    # The stage8 split table is the single authority. Invariant checked here:
    # family-disjointness (one split per family). The hash rule is reported, not enforced,
    # because extensions keep earlier (possibly protective) splits for unchanged families.
    family_splits = defaultdict(set)
    for fam, split, _rule, _case in split_table.values():
        family_splits[fam].add(split)
    if any(len(v) > 1 for v in family_splits.values()):
        raise SystemExit("split table assigns more than one split to a leakage family")
    hash_rule_departures = sum(family_split(f) not in v for f, v in family_splits.items())
    print(f"split: {len(family_splits)} families; {hash_rule_departures} depart from the plain hash rule "
          "(merged/extended families)", flush=True)
    transforms = {}
    if args.transforms:
        for rec in pq.read_table(args.transforms).to_pylist():
            transforms[rec.get("relation_id")] = rec
    eval_600 = {r[0] for r in con.execute(f"select pair_id from '{EVAL_V1}/sampling_frame.parquet' where selected").fetchall()}
    landmark = {r[0] for r in con.execute(
        f"select relation_id from '{IN_EVAL}/stage7_registration_landmark_analysis_v1/primary_relation_metrics.parquet'"
        f" union select relation_id from '{IN_EVAL}/stage7_registration_landmark_analysis_v1/primary_unusable_subjects.parquet'"
    ).fetchall()}
    acc = con.execute("select * from acc").fetchall()
    cols = [d[0] for d in con.description]
    map_rows = []
    missing_family = 0
    for row in acc:
        a = dict(zip(cols, row))
        meta = rmeta[a["render_meta_sha256"]]
        if a["relation_id"] not in split_table:
            missing_family += 1
            continue
        width, height, orientation = photo_frame[a["photo_file_location_id"]]
        t = transforms.get(a["relation_id"])
        map_rows.append({
            "mapping_id": a["relation_id"],
            "accepted_set_id": args.accepted_set_id,
            "normalized_object_id": a["normalized_object_id"],
            "normalized_sha256": a["normalized_sha256"],
            "side": a["side"],
            "photo_id": a["photo_file_location_id"],
            "cad_candidate_ids": a["cad_file_location_ids"],
            "source_record_ids": a["source_record_ids"],
            "project_group_ids": a["project_group_ids"],
            "source_format": a["source_format"],
            "source_group": a["source_group"],
            "cad_distribution_class": (
                "mirrored" if a["normalized_object_id"] in mirrored_objects else "reference_only"
            ),
            "photo_coordinate_frame": PHOTO_FRAME,
            "photo_width": width,
            "photo_height": height,
            "photo_exif_orientation": orientation,
            "render_to_photo_homography": json.loads(a["q75_homography_json"]),
            "render_sha256": a["render_sha256"],
            "render_meta_json": json.dumps(meta, sort_keys=True),
            "render_canvas_size": meta.get("canvas_size"),
            "render_policy": meta.get("render_policy"),
            "board_polygon_photo": json.loads(a["board_polygon_json"]) if a["board_polygon_json"] else None,
            "board_to_render_matrix": json.loads(t["board_to_render_matrix_json"]) if t and t.get("board_to_render_matrix_json") else None,
            "board_to_photo_matrix": json.loads(t["board_to_photo_matrix_json"]) if t and t.get("board_to_photo_matrix_json") else None,
            "board_transform_status": (t.get("reason_code") if t else "not_yet_attached"),
            "acceptance_cohort": a["acceptance_cohort"],
            "acceptance_policy_id": a["acceptance_policy_id"],
            "direct_review_label": a.get("direct_decision_label"),
            "consensus_corner_delta": a["loma_roma_corner_delta"],
            "consensus_threshold": a["consensus_threshold"],
            "q75_inlier_count": a["q75_inlier_count"],
            "loma_inlier_count": a["loma_inlier_count"],
            "joint_source_coverage": a["joint_source_coverage"],
            "projected_area_ratio": a["q75_projected_area_ratio"],
            "projected_in_frame_fraction": a["q75_projected_in_frame_fraction"],
            "projective_distortion": a["projective_distortion"],
            "predicted_route": a["predicted_route"],
            "candidate_rank": a["candidate_rank"],
            "sam_max_score": a.get("sam_max_score"),
            "sam_instance_count": a.get("sam_instance_count"),
            "population_verified": a.get("population_verified"),
            "board_instance_verified": a.get("board_instance_verified"),
            "instance_cluster_id": a.get("stage7_instance_cluster_id"),
            "leakage_family_id": split_table[a["relation_id"]][0],
            "split": split_table[a["relation_id"]][1],
            "split_rule_id": split_table[a["relation_id"]][2],
            "split_extension_case": split_table[a["relation_id"]][3],
            "in_precision_sample_600": a["pair_id"] in eval_600,
            "in_landmark_sample_80": a["relation_id"] in landmark,
            "pair_id": a["pair_id"],
            "v3_mapping_id": a.get("mapping_id"),
            "attempt_origin": a.get("attempt_origin"),
            "photo_alias_ids": a.get("alias_photo_file_location_ids"),
            "visual_group_id": a.get("visual_group_id"),
        })
    if missing_family:
        raise SystemExit(f"{missing_family} mappings lack a row in the split table")
    W.write("mappings", arrow(map_rows),
            "Accepted photo<->CAD mappings: normalized object, side, photo, render->photo "
            "homography, board polygon, board-mm->photo transform where validated, QA fields, split.",
            key="mapping_id")

    # ------------------------------------------------------------------ splits
    fam_rows = defaultdict(lambda: {"mapping_count": 0})
    for r in map_rows:
        f = fam_rows[r["leakage_family_id"]]
        f["leakage_family_id"] = r["leakage_family_id"]
        f["split"] = r["split"]
        f["split_rule_id"] = r["split_rule_id"]
        f["extension_case"] = r["split_extension_case"]
        f["mapping_count"] += 1
    W.write("splits", arrow(list(fam_rows.values())),
            "Family-disjoint train/validation/test split over transitive leakage families "
            "(stage8 split table; rule and merge case per family).",
            key="leakage_family_id")

    # ------------------------------------------------------------------ evaluation
    # The v2 evaluation is of paper-accepted-mappings/v2: key it by the v2 relation id whatever the
    # released accepted set is, and flag whether that mapping is part of this release.
    con.execute(f"create view acc_v2 as select relation_id, pair_id from '{DEFAULT_ACCEPTED}'")
    frame = con.execute(f"""
        select s.pair_id, m.relation_id mapping_id,
               m.relation_id in (select relation_id from acc) in_this_release,
               s.source_format, s.side, s.stratum_size,
               s.stratum_quota, s.inclusion_probability, s.selected
        from '{EVAL_V1}/sampling_frame.parquet' s left join acc_v2 m using (pair_id)
    """).fetchall()
    cols = [d[0] for d in con.description]
    W.write("evaluation/precision_sampling_frame", arrow([dict(zip(cols, r)) for r in frame]),
            "v2 precision evaluation: eligible v2 mappings with strata (format x side) and inclusion "
            "probabilities; mapping_id is the v2 relation id, in_this_release flags membership here.",
            key="pair_id")
    final = con.execute(f"""
        select f.review_id, f.pair_id, m.relation_id mapping_id,
               m.relation_id in (select relation_id from acc) in_this_release, f.source_format, f.side,
               f.reviewer_1_label rater_a_label, f.reviewer_2_label rater_b_label,
               f.reviewer_3_label rater_c_label, f.raw_unanimous, f.adjudication_source,
               f.final_label, f.final_error_family, f.strict_good,
               s.inclusion_probability
        from '{FINAL_ADJ}/final_adjudicated_labels.parquet' f
        left join acc_v2 m using (pair_id)
        left join '{EVAL_V1}/sampling_frame.parquet' s using (pair_id)
    """).fetchall()
    cols = [d[0] for d in con.description]
    W.write("evaluation/precision_final_labels", arrow([dict(zip(cols, r)) for r in final]),
            "v2 precision evaluation: final adjudicated labels of the 600-mapping sample (anonymous "
            "rater slots); mapping_id is the v2 relation id.",
            key="review_id")
    lm = pq.read_table(IN_EVAL / "stage7_registration_landmark_analysis_v1" / "primary_landmark_errors.parquet")
    lm = lm.drop_columns([c for c in ("decision_id", "decision_created_at") if c in lm.column_names])
    lm = lm.append_column("landmark_row_id", pa.array(
        [f"{s}:{lid}" for s, lid in zip(lm.column("subject_id").to_pylist(), lm.column("landmark_id").to_pylist())]))
    W.write("evaluation/landmark_annotations", lm,
            "Blinded landmark correspondences (render pixels <-> photo pixels) and per-landmark "
            "errors of the accepted homography for 76 usable mappings.", key="landmark_row_id")
    for name, desc in (
        ("primary_relation_metrics", "Per-mapping landmark error summaries (76 usable)."),
        ("primary_unusable_subjects", "Landmark subjects judged unusable (4) with reasons."),
        ("repeat_relation_metrics", "Repeat-annotation per-mapping metrics (16 repeats)."),
        ("repeat_cross_annotation_errors", "Repeat vs primary annotation discrepancies."),
        ("repeat_corner_transform_errors", "Repeat vs primary fitted-transform corner errors."),
        ("format_side_metrics", "Landmark error by source format and side."),
    ):
        t = pq.read_table(IN_EVAL / "stage7_registration_landmark_analysis_v1" / f"{name}.parquet")
        t = t.drop_columns([c for c in ("decision_id", "decision_created_at", "reviewer_id") if c in t.column_names])
        W.write(f"evaluation/landmark_{name}", t, desc)
    mb = con.execute(f"""
        with d as (
          select subject_id, label, row_number() over (partition by subject_id order by revision desc, created_at desc) rn
          from '{IN_DECISIONS}/stage7_multiboard_candidate_evaluation_v1/decisions/decisions.parquet'
        )
        select c.review_id, c.relation_id mapping_id, c.pair_id, c.normalized_object_id, c.side,
               c.photo_file_location_id photo_id, c.source_format, d.label final_label,
               (d.label = 'correct_populated_board_instance') accepted
        from '{MULTIBOARD}/evaluation_candidates.parquet' c
        left join d on d.subject_id = c.review_id and d.rn = 1
    """).fetchall()
    cols = [d[0] for d in con.description]
    mb_rows = [dict(zip(cols, r)) for r in mb]
    W.write("evaluation/multiboard_review", arrow(mb_rows),
            "Direct review outcomes for the 410 multi-board candidates (378 accepted).",
            key="review_id")

    # ------------------------------------------------------------------ source records
    scope = con.execute(f"select source_record_id, list(project_group_id) from '{IN}/plan-ecad-accepted-v2/source_record_scope.parquet' group by 1").fetchall()
    scope = dict(scope)
    needed = set(scope)
    for r in photo_rows:
        needed.update(r["source_record_ids"] or [])
    for r in map_rows:
        needed.update(r["source_record_ids"] or [])
    srows = []
    for rid, sid, kind, native, title, url, payload in con.execute(
        f"select source_record_id, source_id, record_kind, native_record_id, title, source_url, native_payload_json from '{SOURCE_METADATA}/source_records.parquet'"
    ).fetchall():
        if rid not in needed:
            continue
        p = json.loads(payload)
        lic = []
        if isinstance(p, dict):
            for k in ("hardwareLicense", "softwareLicense", "documentationLicense", "license_spdx", "license"):
                v = p.get(k)
                if isinstance(v, str) and v.strip():
                    lic.append(f"{k}: {v.strip()}")
                elif isinstance(v, dict) and (v.get("spdx") or v.get("text")):
                    lic.append(f"{k}: {v.get('spdx') or v.get('text')}")
        srows.append({
            "source_record_id": rid, "source_id": sid, "source_name": source_name.get(sid),
            "record_kind": kind, "native_record_id": native, "title": title, "page_url": url,
            "record_license_observations": lic, "project_group_ids": sorted(scope.get(rid, [])),
            "native_payload_json": payload,
        })
    W.write("source_records", arrow(srows),
            "Release-scoped source records (CAD scope, photo claims, mapping provenance) with page "
            "URLs, record-level license observations and the source-native payload.",
            key="source_record_id")

    # ------------------------------------------------------------------ mirrored-file license table
    rec_info = {r["source_record_id"]: (r["title"], r["page_url"], r["source_name"]) for r in srows}
    mirror_rows: dict[str, dict] = {}
    for r in raw_rows:
        if r["distribution_class"] != "mirrored":
            continue
        entry = mirror_rows.setdefault(r["mirror_path"], {
            "mirror_path": r["mirror_path"], "kind": "raw", "content_sha256": r["content_sha256"],
            "size_bytes": r["size_bytes"], "file_ids": [], "original_file_names": set(),
            "license_expressions": set(), "share_alike": False, "source_record_ids": set(),
            "retrieved_at_earliest": None,
        })
        entry["file_ids"].append(r["file_id"])
        entry["original_file_names"].add(r["relative_path"].rsplit("/", 1)[-1])
        entry["license_expressions"].update(r["license_expressions"])
        entry["share_alike"] |= r["share_alike"]
        entry["source_record_ids"].update(r["source_record_ids"] or [])
        if r["file_mtime_utc"] and (entry["retrieved_at_earliest"] is None or r["file_mtime_utc"] < entry["retrieved_at_earliest"]):
            entry["retrieved_at_earliest"] = r["file_mtime_utc"]
    for r in nobj_rows:
        if r["distribution_class"] != "mirrored":
            continue
        entry = mirror_rows.setdefault(r["mirror_path"], {
            "mirror_path": r["mirror_path"], "kind": "normalized_kicad", "content_sha256": r["normalized_sha256"],
            "size_bytes": r["normalized_size_bytes"], "file_ids": [], "original_file_names": set(),
            "license_expressions": set(), "share_alike": False, "source_record_ids": set(),
            "retrieved_at_earliest": None,
        })
        entry["file_ids"].append(r["normalized_object_id"])
        entry["license_expressions"].update(r["license_expressions"])
        entry["share_alike"] |= r["share_alike"]
        entry["source_record_ids"].update(r["source_record_ids"] or [])
    mirror_out = []
    for entry in mirror_rows.values():
        records = sorted(entry["source_record_ids"])
        entry["attribution"] = [
            f"{rec_info[x][2]}: {rec_info[x][0] or ''} <{rec_info[x][1] or ''}>".strip()
            for x in records[:10] if x in rec_info
        ]
        entry["source_record_ids"] = records
        entry["original_file_names"] = sorted(entry["original_file_names"])
        entry["license_expressions"] = sorted(entry["license_expressions"])
        entry["file_ids"] = sorted(entry["file_ids"])
        entry["license_note"] = (
            "Mirrored verbatim under the listed source license(s)/terms."
            if entry["kind"] == "raw" else
            "Normalized KiCad conversion of the source design; follows the listed source license(s)/terms "
            "(share-alike terms apply where flagged)."
        )
        mirror_out.append(entry)
    W.write("mirror_files", arrow(mirror_out),
            "Every hosted file under mirror/: SHA-256, size, license expression(s), attribution, "
            "retrieval date (earliest catalog file time).", key="mirror_path")

    # ------------------------------------------------------------------ manifest
    inputs = {
        "accepted_mappings": str(args.accepted.name), "accepted_mappings_sha256": sha256_file(args.accepted),
        "accepted_filter": args.accepted_filter,
        "accepted_receipt_sha256": sha256_file(args.accepted_receipt),
        "exif_census_success_sha256": sha256_file(EXIF_RECEIPT),
        "photo_urls_sha256": sha256_file(args.photo_urls),
        "photo_dims_sha256": sha256_file(PHOTO_DIMS),
        "objects_sha256": sha256_file(OBJECTS),
        "design_metrics_sha256": sha256_file(DESIGN_METRICS),
        "staging_manifest_sha256": sha256_file(STAGING),
        "inputs_manifest_sha256": {
            n: sha256_file(RUNS / n / "manifest.json") for n in (
                "release-hf-v1-inputs", "release-hf-v1-inputs-rights", "release-hf-v1-inputs-catalog",
                "release-hf-v1-inputs-eval", "release-hf-v1-inputs-decisions")
        },
        "rights_decision_snapshot": "rights_submission_v2_87cb7310c35234373667c0f10ec420fe",
        "distribution_rule": RULE_VERSION,
        "transforms_sha256": sha256_file(args.transforms) if args.transforms else None,
        "split_table_sha256": sha256_file(args.split_table),
    }
    counts = {
        "sources": len(source_rows),
        "board_candidates": len(cand_rows),
        "board_candidates_mirrored": sum(r["distribution_class"] == "mirrored" for r in cand_rows),
        "board_candidates_reference_only": sum(r["distribution_class"] != "mirrored" for r in cand_rows),
        "reference_reasons": dict(Counter(r["reference_reason"] for r in cand_rows if r["reference_reason"])),
        "cad_files": len(raw_rows),
        "cad_files_mirrored": sum(r["distribution_class"] == "mirrored" for r in raw_rows),
        "mirrored_unique_raw_contents": len({r["content_sha256"] for r in raw_rows if r["distribution_class"] == "mirrored"}),
        "mirror_files": len(mirror_out),
        "mirrored_unique_raw_bytes": sum(dict({(r["content_sha256"], r["size_bytes"]) for r in raw_rows if r["distribution_class"] == "mirrored"}).values()),
        "normalized_objects": len(nobj_rows),
        "normalized_objects_mirrored": len(mirrored_objects),
        "photos": len(photo_rows),
        "accepted_photos": len(accepted_photos),
        "mappings": len(map_rows),
        "mappings_mirrored_cad": sum(r["cad_distribution_class"] == "mirrored" for r in map_rows),
        "accepted_objects": len({r["normalized_object_id"] for r in map_rows}),
        "accepted_objects_mirrored": len({r["normalized_object_id"] for r in map_rows if r["cad_distribution_class"] == "mirrored"}),
        "leakage_families": len(fam_rows),
        "split_mappings": dict(Counter(r["split"] for r in map_rows)),
        "split_families": dict(Counter(f["split"] for f in fam_rows.values())),
        "exif_rotated_candidate_photos": sum(r["frames_differ"] for r in photo_rows),
        "exif_rotated_accepted_photos": sum(r["frames_differ"] for r in photo_rows if r["in_accepted_mapping"]),
    }
    manifest = {
        "release": RELEASE, "version": RELEASE_VERSION, "accepted_set_id": args.accepted_set_id,
        "photo_coordinate_frame": PHOTO_FRAME, "tables": W.tables, "counts": counts,
        "inputs": inputs, "license": "CC-BY-4.0 for metadata/mappings/labels; mirrored files keep their own licenses (see cad_files.license_expressions)",
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    # path/host hygiene over every string cell
    offenders = []
    for name, info in W.tables.items():
        t = pq.read_table(staging / info["path"])
        for col in t.column_names:
            if pa.types.is_string(t.schema.field(col).type) or pa.types.is_large_string(t.schema.field(col).type):
                for v in t.column(col).to_pylist():
                    if v and ABSOLUTE.search(v):
                        offenders.append((name, col, v[:120]))
                        break
    (staging / "hygiene.json").write_text(json.dumps(offenders, indent=1) + "\n")
    print(json.dumps(counts, indent=1))
    print(f"hygiene offenders: {len(offenders)}")
    for o in offenders[:20]:
        print("  ", o)
    checksums = []
    for path in sorted(staging.rglob("*")):
        if path.is_file() and path.name not in ("checksums.sha256", "success.json"):
            checksums.append(f"{sha256_file(path)}  {path.relative_to(staging).as_posix()}")
    (staging / "checksums.sha256").write_text("\n".join(checksums) + "\n")
    (staging / "success.json").write_text(json.dumps({
        "schema_version": "release-hf-v1-tables/v1",
        "manifest_sha256": sha256_file(staging / "manifest.json"),
        "checksums_sha256": sha256_file(staging / "checksums.sha256"),
        "hygiene_offenders": len(offenders),
        "built_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }, indent=1) + "\n")
    staging.rename(args.output)
    print(f"promoted {args.output}")


if __name__ == "__main__":
    main()
