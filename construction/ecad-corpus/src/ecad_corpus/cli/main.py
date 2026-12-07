"""The small, portable ``ecad`` command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ecad_corpus import __version__
from ecad_corpus.catalog.runner import CatalogImportRoot, run_catalog_import
from ecad_corpus.normalize import (
    build_pcbrnd_rescue_plan,
    build_smoke_matrix,
    compose_normalization_version,
    run_altium_context_probe,
    run_deferred_prefix_census,
    run_smoke_matrix,
)
from ecad_corpus.release import (
    accept_drift_refresh,
    build_drift_refresh_plan,
    build_materialization_plan,
    build_release,
    build_release_plan,
    execute_drift_refresh,
    generate_release_marimo_notebook,
    materialize_release_shard,
    merge_materializations,
    preflight_r2,
    publish_release,
    validate_release_plan,
    write_release_plan_receipt,
)
from ecad_corpus.review import (
    ReviewSessionError,
    build_quick_session,
    build_table_session,
    serve_forever,
)
from ecad_corpus.sources.metadata_import import AcceptedCatalog, import_source_metadata
from ecad_corpus.stage8 import (
    build_reviewed_coco,
    build_stage8_plan,
    merge_stage8_shards,
    run_stage8_shard,
)

from .catalog_plan import (
    CatalogPlanError,
    RootEnumerationNotAcknowledged,
    build_catalog_plan,
    catalog_run_settings_from_config,
    render_catalog_plan_json,
    render_catalog_plan_text,
    runtime_display_provenance,
)
from .config import EXAMPLE_CONFIG, ConfigError, load_config


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser without performing any I/O."""

    parser = argparse.ArgumentParser(
        prog="ecad",
        description="Portable command-line foundation for the ecad-corpus pipeline.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")

    config_parser = commands.add_parser(
        "config", help="inspect or validate a project configuration"
    )
    config_commands = config_parser.add_subparsers(dest="config_command", required=True)
    config_commands.add_parser("example", help="print a portable configuration template")
    validate_parser = config_commands.add_parser(
        "validate", help="validate configuration structure without probing configured paths"
    )
    validate_parser.add_argument("path", type=Path, help="TOML configuration file")

    catalog_parser = commands.add_parser(
        "catalog", help="plan or run catalog stages with explicit safety gates"
    )
    catalog_commands = catalog_parser.add_subparsers(dest="catalog_command")
    plan_parser = catalog_commands.add_parser(
        "plan",
        help="enumerate one explicitly supplied root's top level and print a read-only plan",
    )
    plan_parser.add_argument("--config", required=True, type=Path, help="TOML configuration file")
    plan_parser.add_argument(
        "--root",
        "--source-root",
        dest="root",
        required=True,
        type=Path,
        help="explicit source root; never selected from config implicitly",
    )
    plan_parser.add_argument("--snapshot-id", required=True, help="portable snapshot ID")
    plan_parser.add_argument(
        "--logical-root-id", required=True, help="portable logical source-root ID"
    )
    plan_parser.add_argument(
        "--batch-size",
        type=_positive_integer,
        default=None,
        help="metadata batch size (overrides catalog.batch_size)",
    )
    plan_parser.add_argument(
        "--acknowledge-root-enumeration",
        action="store_true",
        help="acknowledge read-only enumeration of the explicitly supplied root",
    )
    plan_parser.add_argument(
        "--format",
        "--output-format",
        dest="output_format",
        choices=("json", "text"),
        default="json",
        help="output format (default: json)",
    )
    plan_parser.add_argument(
        "--include-runtime",
        action="store_true",
        help="include clearly labelled noncanonical runtime paths in JSON",
    )

    run_parser = catalog_commands.add_parser(
        "run", help="execute every configured source root as an immutable local catalog"
    )
    run_parser.add_argument("--config", required=True, type=Path, help="TOML configuration file")
    run_parser.add_argument("--snapshot-id", required=True, help="portable snapshot ID")
    run_parser.add_argument(
        "--output-root", required=True, type=Path, help="existing disjoint snapshot output root"
    )
    run_parser.add_argument(
        "--run-root", required=True, type=Path, help="directory for runtime manifest/drift reports"
    )
    run_parser.add_argument(
        "--writer-attestation",
        required=True,
        help="recorded operator evidence that configured roots have no known active writers",
    )
    run_parser.add_argument(
        "--authorization-reference",
        required=True,
        help="reference for the explicit Stage 1 scan authorization",
    )
    run_parser.add_argument(
        "--acknowledge-catalog-scan",
        action="store_true",
        help="acknowledge full recursive metadata traversal of every configured source root",
    )
    run_parser.add_argument("--drift-sample-size", type=_positive_integer, default=256)

    metadata_parser = catalog_commands.add_parser(
        "import-metadata",
        help="flatten known source-native metadata and crosswalk accepted catalog paths",
    )
    metadata_parser.add_argument("--snapshot-id", required=True)
    metadata_parser.add_argument("--hardware-root", required=True, type=Path)
    metadata_parser.add_argument("--oshwa-root", required=True, type=Path)
    metadata_parser.add_argument("--hardware-records", required=True, type=Path)
    metadata_parser.add_argument("--oshwa-records", required=True, type=Path)
    metadata_parser.add_argument("--output-root", required=True, type=Path)
    metadata_parser.add_argument("--acknowledge-source-metadata-read", action="store_true")

    normalize_parser = commands.add_parser(
        "normalize", help="plan or execute explicitly bounded CAD normalization work"
    )
    normalize_commands = normalize_parser.add_subparsers(dest="normalize_command", required=True)
    smoke_plan = normalize_commands.add_parser(
        "smoke-plan", help="build a deterministic representative matrix from catalog metadata"
    )
    smoke_plan.add_argument("--normalization-input", required=True, type=Path)
    smoke_plan.add_argument(
        "--catalog-records",
        required=True,
        action="append",
        type=Path,
        help="accepted merged records.parquet (repeat once per logical root)",
    )
    smoke_plan.add_argument("--legacy-cad-files", required=True, type=Path)
    smoke_plan.add_argument("--legacy-files", required=True, type=Path)
    smoke_plan.add_argument("--legacy-outcomes", required=True, type=Path)
    smoke_plan.add_argument("--output-directory", required=True, type=Path)
    smoke_plan.add_argument("--per-group", type=_positive_integer, default=12)

    smoke_run = normalize_commands.add_parser(
        "smoke-run", help="execute one precomputed matrix (hard bounded to 160 rows)"
    )
    smoke_run.add_argument("--matrix", required=True, type=Path)
    smoke_run.add_argument("--run-root", required=True, type=Path)
    smoke_run.add_argument(
        "--source-root",
        required=True,
        action="append",
        help="runtime LOGICAL_ROOT_ID=PATH mapping (repeat per root)",
    )
    smoke_run.add_argument("--kicad-cli", required=True)
    smoke_run.add_argument("--pcb-rnd")
    smoke_run.add_argument("--pcb-rnd-package-manifest", type=Path)
    smoke_run.add_argument("--timeout", type=_positive_integer, default=300)
    smoke_run.add_argument("--workers", type=_positive_integer, default=1)
    smoke_run.add_argument("--scratch-root", required=True, type=Path)

    rescue_plan = normalize_commands.add_parser(
        "pcb-rnd-rescue-plan",
        help="plan the audited pre-v6 Eagle binary rescue set from canonical evidence",
    )
    rescue_plan.add_argument("--rejection-classifications", required=True, type=Path)
    rescue_plan.add_argument("--production-work-items", required=True, type=Path)
    rescue_plan.add_argument("--output-root", required=True, type=Path)
    rescue_plan.add_argument("--expected-unique-contents", type=_positive_integer, default=120)
    rescue_plan.add_argument("--expected-legacy-rows", type=_positive_integer, default=122)

    census = normalize_commands.add_parser(
        "prefix-census", help="read only 64 KiB prefixes from the deferred candidate queue"
    )
    census.add_argument("--normalization-input", required=True, type=Path)
    census.add_argument("--output-root", required=True, type=Path)
    census.add_argument("--source-root", required=True, action="append")
    census.add_argument("--workers", type=_positive_integer, default=8)
    census.add_argument("--expected-rows", type=_positive_integer, default=3209)

    context_probe = normalize_commands.add_parser(
        "altium-context-probe", help="compare isolated PcbDoc imports with recorded PrjPcb context"
    )
    context_probe.add_argument("--matrix", required=True, type=Path)
    context_probe.add_argument("--output-root", required=True, type=Path)
    context_probe.add_argument("--scratch-root", required=True, type=Path)
    context_probe.add_argument("--source-root", required=True, action="append")
    context_probe.add_argument("--kicad-cli", required=True, action="append")
    context_probe.add_argument("--sample-size", type=_positive_integer, default=4)
    context_probe.add_argument("--timeout", type=_positive_integer, default=300)

    compose = normalize_commands.add_parser(
        "compose-version",
        help="compose parent normalization results with immutable recovery records",
    )
    compose.add_argument("--parent-attempts", required=True, type=Path)
    compose.add_argument("--parent-version-id", required=True)
    compose.add_argument("--recovery-records", required=True, type=Path)
    compose.add_argument(
        "--artifact-root",
        required=True,
        action="append",
        help="runtime ARTIFACT_ROOT_ID=PATH mapping (repeat per recovery root)",
    )
    compose.add_argument("--version-id", required=True)
    compose.add_argument("--output-root", required=True, type=Path)

    release_parser = commands.add_parser(
        "release", help="plan, build, validate, or publish an immutable dataset release"
    )
    release_commands = release_parser.add_subparsers(dest="release_command", required=True)
    release_plan = release_commands.add_parser(
        "plan", help="produce a metadata-only dry run without reading raw assets or uploading"
    )
    release_plan.add_argument("--spec", required=True, type=Path)
    release_plan.add_argument(
        "--table",
        required=True,
        action="append",
        help="release input TABLE_ID=PATH mapping (repeat for every spec table)",
    )
    release_plan.add_argument(
        "--artifact-root",
        required=True,
        action="append",
        help="runtime ARTIFACT_ROOT_ID=PATH mapping for normalized recovery artifacts",
    )
    release_plan.add_argument("--parent-normalization-root", required=True, type=Path)
    release_plan.add_argument("--materialization-merge-root", type=Path)
    release_plan.add_argument(
        "--accepted-delta",
        action="append",
        default=[],
        help="accepted DELTA_ID=PATH_TO_ACCEPTANCE_JSON mapping (repeatable)",
    )
    release_plan.add_argument("--output-root", required=True, type=Path)

    release_validate = release_commands.add_parser(
        "validate-plan", help="validate dry-run checksums, row counts, keys, and safety"
    )
    release_validate.add_argument("--plan-root", required=True, type=Path)
    release_receipt = release_commands.add_parser(
        "receipt", help="write a compact Git-trackable receipt for a validated dry run"
    )
    release_receipt.add_argument("--plan-root", required=True, type=Path)
    release_receipt.add_argument("--output", required=True, type=Path)

    release_build = release_commands.add_parser(
        "build", help="verify local release objects and generate immutable manifests/browser index"
    )
    release_build.add_argument("--spec", required=True, type=Path)
    release_build.add_argument("--plan-root", required=True, type=Path)
    release_build.add_argument(
        "--raw-object-store",
        action="append",
        required=True,
        help="OBJECT_SOURCE=OBJECTS_ROOT mapping (repeatable)",
    )
    release_build.add_argument(
        "--artifact-root",
        action="append",
        default=[],
        help="ARTIFACT_ROOT_ID=PATH mapping for normalized project artifacts (repeatable)",
    )
    release_build.add_argument(
        "--canonical-table",
        action="append",
        required=True,
        help="TABLE_ID=PATH_TO_CANONICAL_PARQUET mapping (repeatable)",
    )
    release_build.add_argument("--workers", type=int, default=4)
    release_build.add_argument("--output-root", required=True, type=Path)

    release_materialize_plan = release_commands.add_parser(
        "materialize-plan", help="create deterministic raw-asset materialization shards"
    )
    release_materialize_plan.add_argument("--release-plan-root", required=True, type=Path)
    release_materialize_plan.add_argument("--output-root", required=True, type=Path)
    release_materialize_plan.add_argument("--shards", type=_positive_integer, default=128)
    release_materialize_shard = release_commands.add_parser(
        "materialize-shard", help="hash and materialize one frozen release shard"
    )
    release_materialize_shard.add_argument("--materialization-plan-root", required=True, type=Path)
    release_materialize_shard.add_argument("--output-root", required=True, type=Path)
    release_materialize_shard.add_argument("--source-root", required=True, action="append")
    release_materialize_shard.add_argument("--shard-id", required=True, type=int)
    release_materialize_shard.add_argument("--workers", type=_positive_integer, default=4)
    release_materialize_merge = release_commands.add_parser(
        "merge-materialization", help="merge all completed frozen materialization shards"
    )
    release_materialize_merge.add_argument("--materialization-plan-root", required=True, type=Path)
    release_materialize_merge.add_argument("--output-root", required=True, type=Path)

    release_refresh_plan = release_commands.add_parser(
        "refresh-plan", help="freeze current stats for exact previously drifted release paths"
    )
    release_refresh_plan.add_argument("--failed-materializations", required=True, type=Path)
    release_refresh_plan.add_argument("--source-root", required=True, action="append")
    release_refresh_plan.add_argument("--selection-reason", required=True)
    release_refresh_plan.add_argument("--expected-rows", required=True, type=_positive_integer)
    release_refresh_plan.add_argument("--output-root", required=True, type=Path)
    release_accept_refresh = release_commands.add_parser(
        "accept-refresh",
        help="record explicit acceptance of a complete bounded current-content delta",
    )
    release_accept_refresh.add_argument("--refresh-execution-root", required=True, type=Path)
    release_accept_refresh.add_argument("--delta-id", required=True)
    release_accept_refresh.add_argument("--acceptance-reference", required=True)
    release_accept_refresh.add_argument("--output", required=True, type=Path)

    release_refresh = release_commands.add_parser(
        "refresh", help="hash/materialize exact files from a frozen drift refresh plan"
    )
    release_refresh.add_argument("--refresh-plan-root", required=True, type=Path)
    release_refresh.add_argument("--source-root", required=True, action="append")
    release_refresh.add_argument("--output-root", required=True, type=Path)
    release_refresh.add_argument("--workers", type=_positive_integer, default=4)

    release_publish = release_commands.add_parser(
        "publish", help="resumably upload a preflighted release to R2"
    )
    release_publish.add_argument("--spec", required=True, type=Path)
    release_publish.add_argument("--build-root", required=True, type=Path)
    release_publish.add_argument("--preflight", required=True, type=Path)
    release_publish.add_argument("--workers", type=int, default=4)
    release_publish.add_argument("--multipart-threshold-mib", type=int, default=64)
    release_publish.add_argument("--part-size-mib", type=int, default=64)
    release_publish.add_argument("--output-root", required=True, type=Path)

    release_r2_preflight = release_commands.add_parser(
        "preflight-r2", help="perform a read-only S3-compatible R2 target preflight"
    )
    release_r2_preflight.add_argument("--spec", required=True, type=Path)
    release_r2_preflight.add_argument("--build-root", required=True, type=Path)
    release_r2_preflight.add_argument("--cors-config", required=True, type=Path)
    release_r2_preflight.add_argument("--account-id")
    release_r2_preflight.add_argument("--sample-objects", type=int, default=16)
    release_r2_preflight.add_argument("--output", required=True, type=Path)

    release_notebook = release_commands.add_parser(
        "notebook", help="generate a checksum-bound Marimo inspection notebook for a release plan"
    )
    release_notebook.add_argument("--plan-root", required=True, type=Path)
    release_notebook.add_argument("--output", required=True, type=Path)

    stage8_parser = commands.add_parser(
        "stage8", help="plan, shard, merge, and conservatively export component projections"
    )
    stage8_commands = stage8_parser.add_subparsers(dest="stage8_command", required=True)
    stage8_plan = stage8_commands.add_parser("plan", help="bind accepted mappings and exact inputs")
    stage8_plan.add_argument(
        "--accepted-policy",
        required=True,
        choices=(
            "paper-accepted-mappings/v2",
            "paper-accepted-mappings/v3",
            "stage8-additive-accepted-relations/v1",
        ),
        help="explicit accepted-relation authority contract; never auto-detected",
    )
    stage8_plan.add_argument("--accepted-mappings", required=True, type=Path)
    stage8_plan.add_argument("--protection-table", type=Path)
    stage8_plan.add_argument("--protection-table-sha256")
    stage8_plan.add_argument("--protection-receipt", type=Path)
    stage8_plan.add_argument("--protection-receipt-sha256")
    stage8_plan.add_argument(
        "--region-boardfit-route",
        choices=("abstain", "marker_fallback"),
        default="abstain",
        help="route region-boardfit renders to the measured marker path (decision 0036)",
    )
    stage8_plan.add_argument("--accepted-receipt", required=True, type=Path)
    stage8_plan.add_argument("--accepted-receipt-sha256", required=True)
    stage8_plan.add_argument("--accepted-mappings-sha256", required=True)
    stage8_plan.add_argument("--explicit-inputs", required=True, type=Path)
    stage8_plan.add_argument("--explicit-inputs-sha256", required=True)
    stage8_plan.add_argument("--shards", required=True, type=_positive_integer)
    stage8_plan.add_argument("--output-directory", required=True, type=Path)
    stage8_shard = stage8_commands.add_parser("run-shard", help="run one exact manifested shard")
    stage8_shard.add_argument("--plan-directory", required=True, type=Path)
    stage8_shard.add_argument("--shard-id", required=True, type=int)
    stage8_shard.add_argument("--project-root", required=True, action="append", type=Path)
    stage8_shard.add_argument("--output-directory", required=True, type=Path)
    stage8_shard.add_argument("--marker-transform-fallback-manifest", type=Path)
    stage8_shard.add_argument("--marker-transform-fallback-manifest-sha256")
    stage8_shard.add_argument("--marker-transform-kicad-appimage", type=Path)
    stage8_merge = stage8_commands.add_parser("merge", help="merge a complete deterministic shard set")
    stage8_merge.add_argument("--plan-directory", required=True, type=Path)
    stage8_merge.add_argument("--shard-directory", required=True, action="append", type=Path)
    stage8_merge.add_argument("--output-directory", required=True, type=Path)
    stage8_coco = stage8_commands.add_parser(
        "export-coco", help="export only explicitly reviewed exhaustive visible annotations"
    )
    stage8_coco.add_argument("--projection-attempts", required=True, type=Path)
    stage8_coco.add_argument("--components", required=True, type=Path)
    stage8_coco.add_argument("--image-authorities", required=True, type=Path)
    stage8_coco.add_argument("--component-authorities", required=True, type=Path)
    stage8_coco.add_argument("--rights-authorities", type=Path)
    stage8_coco.add_argument("--public-release", action="store_true")
    stage8_coco.add_argument("--output-directory", required=True, type=Path)
    stage8_nominal = stage8_commands.add_parser(
        "export-nominal-coco",
        help="nominal design-intent COCO (amodal CAD projection; no human/training authority)",
    )
    stage8_nominal.add_argument("--merge-directory", required=True, type=Path)
    stage8_nominal.add_argument("--output-directory", required=True, type=Path)
    stage8_nominal.add_argument("--split-directory", type=Path)
    stage8_nominal.add_argument("--split-success-sha256")
    stage8_nominal.add_argument("--subset-table", type=Path, help="parquet of relation_id to publish")
    stage8_nominal.add_argument("--subset-table-sha256")
    stage8_nominal.add_argument("--subset-name")
    stage8_public = stage8_commands.add_parser(
        "export-public-labels",
        help="public CC BY 4.0 component labels per rights class (decision 0037; no pixels)",
    )
    for name in ("nominal", "merge", "rights"):
        stage8_public.add_argument(f"--{name}-directory", required=True, type=Path)
        stage8_public.add_argument(f"--{name}-success-sha256", required=True)
    stage8_public.add_argument("--accepted-mappings", required=True, type=Path)
    stage8_public.add_argument("--accepted-mappings-sha256", required=True)
    stage8_public.add_argument("--output-directory", required=True, type=Path)

    review_parser = commands.add_parser("review", help="keyboard-first structured review")
    review_commands = review_parser.add_subparsers(dest="review_command", required=True)
    review_serve = review_commands.add_parser(
        "serve", help="serve one review session; decisions are written server-side"
    )
    review_serve.add_argument(
        "--quick", type=Path, help="quick manifest JSON (labels plus file paths)"
    )
    review_serve.add_argument("--table", type=Path, help="Parquet/CSV/JSONL review rows")
    review_serve.add_argument("--spec", type=Path, help="review-spec/v1 file for --table")
    review_serve.add_argument(
        "--media-root",
        action="append",
        default=[],
        help="ROOT_ID=PATH mapping used to resolve media:// URIs (repeatable)",
    )
    review_serve.add_argument("--decisions-root", required=True, type=Path)
    review_serve.add_argument("--host", default="0.0.0.0")
    review_serve.add_argument("--port", type=int, default=8987)
    review_serve.add_argument("--reviewer", default="reviewer")
    return parser


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit status."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "config":
        if args.config_command == "example":
            print(EXAMPLE_CONFIG, end="")
            return 0
        try:
            load_config(args.path)
        except ConfigError as exc:
            print(f"ecad: invalid configuration: {exc}", file=sys.stderr)
            return 2
        print(f"Configuration is valid (no configured paths were probed): {args.path}")
        return 0
    if args.command == "catalog":
        if args.catalog_command == "plan":
            try:
                config = load_config(args.config)
                plan = build_catalog_plan(
                    config,
                    root=args.root,
                    snapshot_id=args.snapshot_id,
                    logical_root_id=args.logical_root_id,
                    acknowledge_root_enumeration=args.acknowledge_root_enumeration,
                    batch_size=args.batch_size,
                    config_path=args.config,
                )
            except RootEnumerationNotAcknowledged as exc:
                print(f"ecad: {exc}", file=sys.stderr)
                return 2
            except (ConfigError, CatalogPlanError, OSError) as exc:
                print(f"ecad: cannot build catalog plan: {exc}", file=sys.stderr)
                return 2
            runtime = runtime_display_provenance(
                root=args.root,
                config_path=args.config,
                plan=plan,
            )
            if args.output_format == "json":
                print(
                    render_catalog_plan_json(
                        plan, runtime=runtime if args.include_runtime else None
                    )
                )
            else:
                print(render_catalog_plan_text(plan, runtime=runtime))
            return 0
        if args.catalog_command == "run":
            if not args.acknowledge_catalog_scan:
                print(
                    "ecad: catalog run requires --acknowledge-catalog-scan; "
                    "no source roots were accessed",
                    file=sys.stderr,
                )
                return 2
            try:
                config = load_config(args.config)
                config_base = args.config.resolve().parent
                roots = tuple(
                    CatalogImportRoot(
                        logical_root_id=value["id"],
                        runtime_path=_resolve_config_path(config_base, value["path"]),
                    )
                    for value in config["source_roots"]
                )
                summary = run_catalog_import(
                    roots=roots,
                    output_root=args.output_root,
                    run_root=args.run_root,
                    snapshot_id=args.snapshot_id,
                    settings=catalog_run_settings_from_config(config),
                    writer_attestation=args.writer_attestation,
                    authorization_reference=args.authorization_reference,
                    drift_sample_size=args.drift_sample_size,
                )
            except (ConfigError, CatalogPlanError, OSError, ValueError) as exc:
                print(f"ecad: catalog run failed: {exc}", file=sys.stderr)
                return 2
            print(f"catalog run manifest: {summary.run_manifest}")
            for root in summary.roots:
                print(
                    f"{root.logical_root_id}: records={root.record_count} "
                    f"issues={root.issue_count} drift_clean={root.drift_clean}"
                )
            return 0 if summary.successful else 1
        if args.catalog_command == "import-metadata":
            if not args.acknowledge_source_metadata_read:
                print(
                    "ecad: metadata import requires --acknowledge-source-metadata-read; "
                    "no source metadata was read",
                    file=sys.stderr,
                )
                return 2
            try:
                summary = import_source_metadata(
                    snapshot_id=args.snapshot_id,
                    hardware_root=args.hardware_root,
                    oshwa_root=args.oshwa_root,
                    accepted_catalogs=(
                        AcceptedCatalog("legacy_hw", args.hardware_records),
                        AcceptedCatalog("legacy_oshwa", args.oshwa_records),
                    ),
                    output_root=args.output_root,
                )
            except (OSError, ValueError) as exc:
                print(f"ecad: source metadata import failed: {exc}", file=sys.stderr)
                return 2
            print(f"source metadata directory: {summary.directory}")
            print(
                f"sources={summary.source_count} records={summary.record_count} "
                f"claims={summary.claim_count} matched={summary.matched_claim_count} "
                f"issues={summary.issue_count}"
            )
            return 0
        print(
            "ecad: a complete explicit subcommand is required for catalog; "
            "no source roots were accessed",
            file=sys.stderr,
        )
        return 2
    if args.command == "normalize":
        try:
            if args.normalize_command == "smoke-plan":
                summary = build_smoke_matrix(
                    normalization_input=args.normalization_input,
                    catalog_records=tuple(args.catalog_records),
                    legacy_cad_files=args.legacy_cad_files,
                    legacy_files=args.legacy_files,
                    legacy_outcomes=args.legacy_outcomes,
                    output_directory=args.output_directory,
                    per_group=args.per_group,
                )
                print(f"normalization smoke matrix: {summary.matrix_path}")
                print(f"rows={summary.row_count} groups={summary.counts_by_group}")
                print(f"easyeda={summary.easyeda_probe_status}")
                return 0
            if args.normalize_command == "pcb-rnd-rescue-plan":
                summary = build_pcbrnd_rescue_plan(
                    rejection_classifications=args.rejection_classifications,
                    production_work_items=args.production_work_items,
                    output_root=args.output_root,
                    expected_unique_contents=args.expected_unique_contents,
                    expected_legacy_rows=args.expected_legacy_rows,
                )
                print(
                    f"pcb-rnd rescue plan: contents={summary.unique_contents} "
                    f"legacy_rows={summary.legacy_rows} matrix={summary.matrix_path}"
                )
                return 0
            if args.normalize_command == "compose-version":
                summary = compose_normalization_version(
                    parent_attempts=args.parent_attempts,
                    recovery_records=args.recovery_records,
                    artifact_roots=_keyed_paths(args.artifact_root, option="--artifact-root"),
                    output_root=args.output_root,
                    parent_version_id=args.parent_version_id,
                    version_id=args.version_id,
                )
                print(
                    f"normalization version: parent={summary.parent_successes}/"
                    f"{summary.parent_rows} added={summary.added_materializations} "
                    f"effective={summary.effective_materializations} "
                    f"output={summary.output_root}"
                )
                return 0
            roots = _keyed_paths(args.source_root, option="--source-root")
            if args.normalize_command == "prefix-census":
                summary = run_deferred_prefix_census(
                    normalization_input=args.normalization_input,
                    source_roots=roots,
                    output_root=args.output_root,
                    workers=args.workers,
                    expected_rows=args.expected_rows,
                )
                print(
                    f"prefix census: rows={summary.rows} pads_ascii={summary.pads_ascii} "
                    f"output={summary.output_root}"
                )
                return 0
            if args.normalize_command == "altium-context-probe":
                output = run_altium_context_probe(
                    matrix_path=args.matrix,
                    source_roots=roots,
                    output_root=args.output_root,
                    scratch_root=args.scratch_root,
                    tools=tuple(args.kicad_cli),
                    sample_size=args.sample_size,
                    timeout=args.timeout,
                )
                print(f"Altium context probe: {output}")
                return 0
            summary = run_smoke_matrix(
                matrix_path=args.matrix,
                run_root=args.run_root,
                source_roots=roots,
                kicad_cli=args.kicad_cli,
                timeout=args.timeout,
                workers=args.workers,
                scratch_root=args.scratch_root,
                pcb_rnd=args.pcb_rnd,
                pcb_rnd_package_manifest=args.pcb_rnd_package_manifest,
            )
            print(
                f"normalization smoke run: rows={summary.rows} succeeded={summary.succeeded} "
                f"failed={summary.failed} skipped_existing={summary.skipped_existing}"
            )
            return 0
        except (FileExistsError, OSError, RuntimeError, ValueError) as exc:
            print(f"ecad: normalization smoke failed: {exc}", file=sys.stderr)
            return 2
    if args.command == "release":
        try:
            if args.release_command == "plan":
                summary = build_release_plan(
                    spec_path=args.spec,
                    tables=_keyed_paths(args.table, option="--table"),
                    artifact_roots=_keyed_paths(args.artifact_root, option="--artifact-root"),
                    parent_normalization_root=args.parent_normalization_root,
                    materialization_merge_root=args.materialization_merge_root,
                    accepted_deltas=_keyed_paths(args.accepted_delta, option="--accepted-delta"),
                    output_root=args.output_root,
                )
                print(
                    f"release dry run: release={summary.release_id} "
                    f"candidates={summary.board_candidates} "
                    f"effective={summary.effective_materializations} "
                    f"raw_assets={summary.raw_assets} "
                    f"unresolved_hashes={summary.unresolved_raw_hashes} "
                    f"output={summary.output_root}"
                )
                return 0
            if args.release_command == "refresh-plan":
                summary = build_drift_refresh_plan(
                    failed_materializations=args.failed_materializations,
                    source_roots=_keyed_paths(args.source_root, option="--source-root"),
                    selection_reason=args.selection_reason,
                    expected_rows=args.expected_rows,
                    output_root=args.output_root,
                )
                print(
                    f"release drift refresh plan: rows={summary.rows} "
                    f"fingerprint={summary.fingerprint} output={summary.output_root}"
                )
                return 0
            if args.release_command == "accept-refresh":
                output = accept_drift_refresh(
                    refresh_execution_root=args.refresh_execution_root,
                    delta_id=args.delta_id,
                    acceptance_reference=args.acceptance_reference,
                    output=args.output,
                )
                print(f"accepted release drift refresh: {output}")
                return 0
            if args.release_command == "refresh":
                summary = execute_drift_refresh(
                    refresh_plan_root=args.refresh_plan_root,
                    source_roots=_keyed_paths(args.source_root, option="--source-root"),
                    output_root=args.output_root,
                    workers=args.workers,
                )
                print(
                    f"release drift refresh: rows={summary.rows} succeeded={summary.succeeded} "
                    f"failed={summary.failed} output={summary.output_root}"
                )
                return 0
            if args.release_command == "build":
                summary = build_release(
                    spec_path=args.spec,
                    plan_root=args.plan_root,
                    raw_object_stores=_keyed_paths(
                        args.raw_object_store, option="--raw-object-store"
                    ),
                    artifact_roots=_keyed_paths(args.artifact_root, option="--artifact-root"),
                    canonical_tables=_keyed_paths(args.canonical_table, option="--canonical-table"),
                    output_root=args.output_root,
                    workers=args.workers,
                )
                print(
                    "release build: "
                    f"release={args.release_id if hasattr(args, 'release_id') else 'configured'} "
                    f"objects={summary.objects} bytes={summary.object_bytes} "
                    f"output={summary.output_root}"
                )
                return 0
            if args.release_command == "materialize-plan":
                summary = build_materialization_plan(
                    release_plan_root=args.release_plan_root,
                    output_root=args.output_root,
                    shard_count=args.shards,
                )
                print(
                    f"release materialization plan: rows={summary.rows} shards={summary.shards} "
                    f"estimated_bytes={summary.estimated_bytes} output={summary.output_root}"
                )
                return 0
            if args.release_command == "materialize-shard":
                summary = materialize_release_shard(
                    materialization_plan_root=args.materialization_plan_root,
                    output_root=args.output_root,
                    source_roots=_keyed_paths(args.source_root, option="--source-root"),
                    shard_id=args.shard_id,
                    workers=args.workers,
                )
                print(
                    f"release materialization shard: shard={summary.shard_id} "
                    f"succeeded={summary.succeeded} failed={summary.failed} "
                    f"bytes={summary.bytes_read} no_op={summary.skipped_existing}"
                )
                return 0
            if args.release_command == "merge-materialization":
                output = merge_materializations(
                    materialization_plan_root=args.materialization_plan_root,
                    output_root=args.output_root,
                )
                print(f"release materialization merge: {output}")
                return 0
            if args.release_command == "publish":
                summary = publish_release(
                    spec_path=args.spec,
                    build_root=args.build_root,
                    preflight_path=args.preflight,
                    output_root=args.output_root,
                    workers=args.workers,
                    multipart_threshold=args.multipart_threshold_mib * 1024 * 1024,
                    part_size=args.part_size_mib * 1024 * 1024,
                )
                print(
                    f"release published: objects={summary.objects} uploaded={summary.uploaded} "
                    f"skipped={summary.skipped} output={summary.output_root}"
                )
                return 0
            if args.release_command == "preflight-r2":
                output = preflight_r2(
                    spec_path=args.spec,
                    build_root=args.build_root,
                    cors_config=args.cors_config,
                    account_id=args.account_id,
                    sample_objects=args.sample_objects,
                    output=args.output,
                )
                print(f"R2 preflight receipt: {output}")
                return 0
            if args.release_command == "notebook":
                output = generate_release_marimo_notebook(
                    plan_root=args.plan_root, output=args.output
                )
                print(f"release Marimo notebook: {output}")
                return 0
            if args.release_command == "validate-plan":
                result = validate_release_plan(args.plan_root)
                print(json.dumps(result, indent=2, sort_keys=True))
                return 0
            output = write_release_plan_receipt(plan_root=args.plan_root, output=args.output)
            print(f"release plan receipt: {output}")
            return 0
        except (FileExistsError, OSError, RuntimeError, ValueError) as exc:
            print(f"ecad: release command failed: {exc}", file=sys.stderr)
            return 2
    if args.command == "stage8":
        try:
            if args.stage8_command == "plan":
                result = build_stage8_plan(
                    accepted_mappings=args.accepted_mappings,
                    accepted_receipt=args.accepted_receipt,
                    explicit_inputs=args.explicit_inputs,
                    accepted_mappings_sha256=args.accepted_mappings_sha256,
                    accepted_receipt_sha256=args.accepted_receipt_sha256,
                    explicit_inputs_sha256=args.explicit_inputs_sha256,
                    accepted_policy=args.accepted_policy,
                    output_directory=args.output_directory,
                    shard_count=args.shards,
                    protection_table=args.protection_table,
                    protection_table_sha256=args.protection_table_sha256,
                    protection_receipt=args.protection_receipt,
                    protection_receipt_sha256=args.protection_receipt_sha256,
                    region_boardfit_route=args.region_boardfit_route,
                )
            elif args.stage8_command == "run-shard":
                result = run_stage8_shard(
                    plan_directory=args.plan_directory,
                    shard_id=args.shard_id,
                    output_directory=args.output_directory,
                    allowed_project_roots=tuple(args.project_root),
                    marker_fallback_manifest=args.marker_transform_fallback_manifest,
                    marker_fallback_manifest_sha256=(
                        args.marker_transform_fallback_manifest_sha256
                    ),
                    marker_fallback_kicad_appimage=args.marker_transform_kicad_appimage,
                )
            elif args.stage8_command == "merge":
                result = merge_stage8_shards(
                    plan_directory=args.plan_directory,
                    shard_directories=tuple(args.shard_directory),
                    output_directory=args.output_directory,
                )
            elif args.stage8_command == "export-public-labels":
                from ecad_corpus.stage8.public_labels import export_public_labels

                result = export_public_labels(
                    nominal_directory=args.nominal_directory,
                    nominal_success_sha256=args.nominal_success_sha256,
                    merge_directory=args.merge_directory,
                    merge_success_sha256=args.merge_success_sha256,
                    rights_directory=args.rights_directory,
                    rights_success_sha256=args.rights_success_sha256,
                    accepted_mappings=args.accepted_mappings,
                    accepted_mappings_sha256=args.accepted_mappings_sha256,
                    output_directory=args.output_directory,
                )
            elif args.stage8_command == "export-nominal-coco":
                from ecad_corpus.stage8.nominal_coco import export_nominal_coco

                result = export_nominal_coco(
                    merge_directory=args.merge_directory,
                    output_directory=args.output_directory,
                    split_directory=args.split_directory,
                    split_success_sha256=args.split_success_sha256,
                    subset_table=args.subset_table,
                    subset_table_sha256=args.subset_table_sha256,
                    subset_name=args.subset_name,
                )
            else:
                result = build_reviewed_coco(
                    projection_attempts=args.projection_attempts,
                    components=args.components,
                    image_authorities=args.image_authorities,
                    component_authorities=args.component_authorities,
                    rights_authorities=args.rights_authorities,
                    public_release=args.public_release,
                    output_directory=args.output_directory,
                )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        except (FileExistsError, OSError, RuntimeError, ValueError) as exc:
            print(f"ecad: Stage 8 command failed: {exc}", file=sys.stderr)
            return 2

    if args.command == "review":
        try:
            if bool(args.quick) == bool(args.table):
                raise ReviewSessionError("use exactly one of --quick or --table")
            if args.quick:
                session = build_quick_session(args.quick)
            else:
                if not args.spec:
                    raise ReviewSessionError("--table requires --spec")
                session = build_table_session(
                    table_path=args.table,
                    spec_path=args.spec,
                    media_roots=_keyed_paths(args.media_root, option="--media-root"),
                )
            serve_forever(
                session,
                args.decisions_root,
                host=args.host,
                port=args.port,
                reviewer_id=args.reviewer,
            )
            return 0
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"ecad: review serve failed: {exc}", file=sys.stderr)
            return 2

    parser.error(f"unknown command: {args.command}")
    return 2


def _resolve_config_path(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _keyed_paths(values: list[str], *, option: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        key, separator, raw_path = value.partition("=")
        if not separator or not key or not raw_path:
            raise ValueError(f"{option} requires LOGICAL_ID=PATH, got {value!r}")
        if key in result:
            raise ValueError(f"duplicate {option} logical ID: {key}")
        result[key] = Path(raw_path)
    return result
