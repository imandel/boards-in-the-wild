"""Per-project-group license observations and the option-1 distribution class.

Release rights decisions (2026-09-29):
  * option 1 -- mirror the frozen submission policy's ``mirror_raw`` set minus the TI
    ``restricted_verbatim_noncommercial`` tier; everything else is reference-only;
  * (a) any candidate whose recorded license evidence is noncommercial (CC-BY-NC-*)
    is reference-only, like TI;
  * (b) normalized files / full geometry from share-alike sources carry the source
    license; CC BY 4.0 covers only our metadata, mappings and component-level labels;
  * (c) the accepted source-terms groups (Arduino, Espressif, Bus Pirate, u-blox,
    Pixhawk) stay mirrored with their exact terms recorded per file.

The observations re-read the same checksummed evidence tables that produced the
frozen research union (rights_research_v6/build_research_union.py) and emit one row per
(project group, evidence reason, expression) so every mirrored file can list its terms.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import duckdb

RULE_VERSION = "boards-in-the-wild.distribution-class/v1"
OPEN = "(distribution_mode = 'mirror_raw' and mirror_tier = 'license_or_terms_governed')"
OHWR_HARDWARE = {
    "CC-BY-SA-4.0", "CC0-1.0", "CERN-OHL-1.1", "CERN-OHL-1.2", "CERN-OHL-W-2.0", "TAPR-OHL-1.0",
}
# Source-level terms accepted by the frozen policy. The SPDX id is used only where the
# source's own terms name that license; otherwise a LicenseRef names the terms page.
SOURCE_TERMS_EXPRESSION = {
    "arduino": "CC-BY-SA-4.0",
    "buspirate": "CC0-1.0",
    "espressif": "Apache-2.0",
    "pixhawk": "CC-BY-SA-3.0",
    "ublox": "LicenseRef-u-blox-deliverable-terms",
    "ti": "LicenseRef-TI-terms-of-use",
}
OSHWA_LABELS = {
    "CERN OHL": "LicenseRef-OSHWA-CERN-OHL",
    "TAPR": "TAPR-OHL-1.0",
    "CC BY": "CC-BY-4.0",
    "CC BY-SA": "CC-BY-SA-4.0",
    "CC0": "CC0-1.0",
    "GPL": "LicenseRef-OSHWA-GPL",
    "Solderpad": "LicenseRef-OSHWA-Solderpad",
}


def _flags(text: str) -> tuple[bool, bool, bool]:
    upper = text.upper().replace(" ", "-")
    noncommercial = "-NC" in upper or "NONCOMMERCIAL" in upper or "NON-COMMERCIAL" in upper
    no_derivatives = "-ND" in upper or "NODERIV" in upper
    share_alike = any(
        token in upper for token in ("-SA", "GPL", "CERN-OHL-S", "CERN-OHL-1.", "TAPR", "SHAREALIKE")
    ) and "LGPL" not in upper
    return noncommercial, share_alike, no_derivatives


def _obs_id(*parts: str) -> str:
    return "license_obs_" + hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:24]


def license_observations(inputs: Path, rights: Path, source_metadata: Path) -> list[dict]:
    """One row per (project group, evidence reason, expression)."""

    con = duckdb.connect()
    groups = {
        g: set(reasons)
        for g, reasons in con.execute(
            f"select project_group_id, evidence_reasons from "
            f"'{inputs}/rights_research_v6/project_group_rights_research.parquet'"
        ).fetchall()
    }
    rows: dict[str, dict] = {}

    def add(group: str, reason: str, expression: str, label: str, url, evidence_sha, via: str):
        if reason not in groups.get(group, ()):
            return
        nc, sa, nd = _flags(f"{expression} {label}")
        key = _obs_id(group, reason, expression, url or "", evidence_sha or "")
        rows[key] = {
            "observation_id": key,
            "project_group_id": group,
            "evidence_reason": reason,
            "license_expression": expression,
            "license_label": label,
            "evidence_url": url,
            "evidence_sha256": evidence_sha,
            "observed_via": via,
            "noncommercial": nc,
            "share_alike": sa,
            "no_derivatives": nd,
        }

    # recognized repository-root license files (read from the corpus copy, 2026-07)
    for g_json, exprs, placement, status, repo, rel, urls, sha in con.execute(
        f"select project_group_ids_json, all_candidate_expressions_json, path_placement, status,"
        f" repository, relative_path, source_urls_json, content_sha256 from "
        f"'{rights}/license_evidence_v3/license_claim_results.parquet'"
    ).fetchall():
        if placement != "repository_root" or status != "succeeded":
            continue
        url_list = json.loads(urls or "[]")
        name = rel.rsplit("/", 1)[-1]
        url = (url_list[0].rstrip("/") + "/blob/HEAD/" + name) if url_list else None
        for g in json.loads(g_json):
            for expression in json.loads(exprs or "[]"):
                add(g, "recognized_repository_root_license", expression, f"repository root file {name}",
                    url, sha, "corpus_license_file")
    # OSHWA registry hardware-license field
    scope = defaultdict(set)
    for record, group in con.execute(
        f"select source_record_id, project_group_id from "
        f"'{inputs}/plan-ecad-accepted-v2/source_record_scope.parquet'"
    ).fetchall():
        scope[record].add(group)
    for record, payload, url in con.execute(
        f"select source_record_id, native_payload_json, source_url from "
        f"'{source_metadata}/source_records.parquet' where record_kind = 'oshwa_project'"
    ).fetchall():
        if record not in scope:
            continue
        label = str(json.loads(payload).get("hardwareLicense") or "").strip()
        if not label or label in {"Other", "CERN"}:
            continue
        expression = OSHWA_LABELS.get(label, label)
        for g in scope[record]:
            add(g, "specific_oshwa_hardware_license", expression, f"OSHWA hardwareLicense: {label}",
                url, None, "oshwa_registry")
    # accepted source terms
    source_terms = {
        native: json.loads(meta or "{}").get("license") or {}
        for native, meta in con.execute(
            f"select native_source_id, metadata_json from '{source_metadata}/sources.parquet'"
        ).fetchall()
    }
    for g, reasons in groups.items():
        for reason in reasons:
            if reason.startswith("accepted_source_terms:"):
                source = reason.split(":", 1)[1]
                terms = source_terms.get(source, {})
                add(g, reason, SOURCE_TERMS_EXPRESSION[source], terms.get("text") or source,
                    terms.get("url"), None, "source_terms")
    # current GitHub root license (API, 2026-07) and custom root license texts
    repo_groups = {}
    for repo, gs, spdx, url, commit in con.execute(
        f"select repository, project_group_ids, license_spdx, url, head_commit from "
        f"'{rights}/rights_research_v1/github_repository_license_observations.parquet'"
    ).fetchall():
        repo_groups[repo.lower()] = gs
        if spdx not in (None, "NOASSERTION"):
            for g in gs:
                add(g, "current_github_root_license", spdx, f"GitHub license API ({commit or 'HEAD'})",
                    url, None, "github_api")
    for repo, exprs, url, sha in con.execute(
        f"select repository, all_candidate_expressions_json, html_url, content_sha256 from "
        f"'{rights}/rights_research_v2/github_custom_license_observations.parquet'"
    ).fetchall():
        for expression in json.loads(exprs or "[]"):
            for g in repo_groups.get(repo.lower(), ()):
                add(g, "current_github_root_license", expression, "GitHub root license text",
                    url, sha, "github_license_file")
    # OHWR
    for gs, exprs, url, sha in con.execute(
        f"select project_group_ids, all_candidate_expressions_json, coalesce(final_url, url),"
        f" content_sha256 from '{rights}/rights_research_v3/ohwr_license_url_observations.parquet'"
    ).fetchall():
        for expression in set(json.loads(exprs or "[]")) & OHWR_HARDWARE:
            for g in gs:
                add(g, "current_ohwr_path_hardware_license", expression, "OHWR license URL",
                    url, sha, "ohwr_license_url")
    for gs, expression, url, path, sha in con.execute(
        f"select project_group_ids, candidate_expression, project_url, license_path, content_sha256"
        f" from '{rights}/rights_research_v4/ohwr_gitlab_root_license_observations.parquet'"
    ).fetchall():
        if not path:
            continue
        for g in gs:
            add(g, "current_ohwr_root_license", expression or "LicenseRef-OHWR-root-license",
                f"OHWR root license file {path}", url, sha, "ohwr_root_license")
    return sorted(rows.values(), key=lambda r: (r["project_group_id"], r["observation_id"]))


def group_flags(observations: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(
        lambda: {"expressions": set(), "noncommercial": False, "share_alike": False,
                 "no_derivatives": False}
    )
    for row in observations:
        entry = out[row["project_group_id"]]
        entry["expressions"].add(row["license_expression"])
        entry["noncommercial"] |= row["noncommercial"]
        entry["share_alike"] |= row["share_alike"]
        entry["no_derivatives"] |= row["no_derivatives"]
    return out
