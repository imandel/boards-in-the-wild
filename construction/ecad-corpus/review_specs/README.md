# Minimal review contracts

These files specify the review data contract (schemas and presentation modes) rather than
a web application or labeling UI. `minimal_review.yaml` is JSON-compatible
YAML so it can be loaded with the standard library; human-authored YAML may use
the optional YAML parser.

`review-spec/v1` names input row columns for the supported presentation modes:
`single_image`, `side_by_side`, `overlay`, `ranked_gallery`,
`coco_component_overlay`, `point_correspondence`, `structured_form`, and
`geometry_form`. Media columns contain URI values resolved by the server; an
optional `sha256_field` binds served bytes to the review row. Host-specific
absolute paths are rejected by the Python contract.

Session construction hashes every resolved media file once per path. When a
`sha256_field` is declared, construction rejects a mismatch before serving; the
actual digest is retained in the session, rechecked on every GET, and included in
the content fingerprint with the normalized spec, ordered subjects, metadata,
rank, and geometry.

Pre-fingerprint non-geometry decision roots remain reopenable only when task ID,
spec ID, layout, ordered subjects, and form payload match exactly; reopening does
not rewrite their manifest. Geometry roots always require a content fingerprint.

`geometry_form` combines structured fields with one bounded annotation profile.
`visible_contact` has read-only reference polygons, one editable polygon set, and
two ordered, declaratively titled points. Its overall status options are exactly
`visible_complete`, `visible_partial`, `not_visible`, and `unclear`; each point's
status options are exactly `visible`, `occluded_or_not_visible`, `outside_crop`,
`not_applicable_contact_type`, and `unclear`. `point_marker` has exactly one
declaratively titled point and no editable polygon set, but may show immutable
reference polygons for context. Its overall and point statuses are exactly `visible`,
`not_visible`, and `unclear`. Each `annotation.points` entry declares `key`, `title`,
and `status_field`; `annotation.status_field` independently names the overall status.
The geometry payload stores each point key as raw `[x, y]` or `null`; status exists
only in `fields[status_field]`, never beside the coordinate. Both profiles name an
image media key and image-size field. Their append-only
`geometry-form/v1` payload stores `fields`, `geometry`, `notes`, and bound `context`.
Coordinates use crop pixel-edge space. The server rejects out-of-bounds, degenerate,
self-intersecting, oversized, or semantically inconsistent geometry.

`review-decision/v1` is an immutable JSON object written one line at a time to a
server-owned JSONL append log. `revision` is the subject-local optimistic
revision and `base_revision` must equal `revision - 1`. Concurrent labels at one
revision are retained and reported by replay as conflicts. A later revision can
identify records it resolves; no record is edited in place.

The append-only JSONL log is the write authority. `compact_to_parquet()` creates
the deterministic PyArrow projection used for inspection and downstream joins.

`paired_point_marker` extends the bounded geometry profiles to two independently
statused points without an editable polygon set. Overall and per-point statuses
use `visible`, `not_visible`, `unclear`. Overall `visible` requires at least one
visible point; overall `not_visible` requires both not visible; overall `unclear`
requires at least one unclear point and no coordinates. Visible points require
coordinates; the other statuses require null. Points are never seeded from model
geometry. Optional read-only reference polygons start hidden in this profile and
toggle with H (first reference group cyan, second orange). Keys 1/2 select the point
to place or replace; Enter completes; existing zoom/pan and navigation remain.
These controls do not confer independent-evaluation authority: the review spec's
context and cohort provenance must state whether model-assisted review is intended.

Geometry autosave queues preserve edits made during an in-flight completion before
navigating to the next subject. The paired-profile browser fixture exercises this
race against a separate test decision root, never against human review decisions.
