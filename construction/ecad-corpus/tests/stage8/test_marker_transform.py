from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pytest

import ecad_corpus.stage8.marker_transform as marker_transform
from ecad_corpus.cli.main import build_parser
from ecad_corpus.stage8.marker_transform import (
    KICAD_APPIMAGE_ARTIFACT_CONTRACT,
    KICAD_APPIMAGE_INVOCATION_CONTRACT,
    KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
    MARKER_FALLBACK_CONTRACT,
    PINNED_KICAD_APPIMAGE_SHA256,
    PINNED_KICAD_CLI_VERSION,
    _export_svg,
    _recipe_layers,
    _run_version,
    _validate_radius_affine_scale,
    _write_runtime_appimage,
    derive_marker_board_to_render_transform,
    inject_markers,
    marker_layout,
    marker_svg_points,
    prepare_marker_runtime,
    rasterize_boardfit,
    solve_marker_affine,
)
from ecad_corpus.stage8.pipeline import (
    MARKER_FALLBACK_MANIFEST_VERSION,
    MARKER_FALLBACK_POLICY,
    _read_marker_fallback_manifest,
    sha256_file,
)
from ecad_corpus.stage8.transforms import (
    RENDER_FRAME_EXACT_TOLERANCE_MM,
    RENDER_FRAME_MIL_TOLERANCE_MM,
    board_to_render_matrix,
    transform_point,
)


def _svg(markers, *, collision: bool = False) -> bytes:
    circles = []
    if collision:
        circles.append(f'<circle cx="150" cy="80" r="{markers[0].radius * 2:.9g}"/>')
    for marker in markers:
        x, y = marker.center
        circles.append(
            f'<circle cx="{2 * x + 5:.9g}" cy="{2 * y + 7:.9g}" r="{2 * marker.radius:.9g}"/>'
        )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="200mm" height="150mm" '
        'viewBox="0 0 200 150">'
        '<g style="fill:#000000; fill-opacity:1; stroke:none;">'
        '<circle cx="1" cy="1" r="0.123"/></g>'
        '<g transform="translate(0 0) scale(1 1)">'
        '<g style="fill:#000000; fill-opacity:1.0000; stroke:none;">'
        + "".join(circles)
        + "</g></g></svg>"
    ).encode()


def test_marker_injection_affine_and_held_out_validation_fail_closed() -> None:
    markers = marker_layout((10.0, 20.0, 110.0, 70.0))
    board = '(kicad_pcb (version 20240108) (property "quoted" "value ) text"))\n'
    marked = inject_markers(board, markers)
    assert board.count("(gr_circle") == 0
    assert marked.count("(gr_circle") == 4
    assert marked.rstrip().endswith(")")
    assert all('(layer "User.1")' in line for line in marked.splitlines() if "gr_circle" in line)

    svg_points, parse_details = marker_svg_points(_svg(markers), markers)
    matrix, solve_details = solve_marker_affine(markers, svg_points)
    assert transform_point(matrix, markers[3].center) == pytest.approx(svg_points[3])
    assert matrix[0] == pytest.approx((2, 0, 5))
    assert matrix[1] == pytest.approx((0, 2, 7))
    assert matrix[2] == pytest.approx((0, 0, 1))
    assert parse_details["radius_scale"] == pytest.approx(2)
    assert solve_details["held_out_residual_svg"] < 1e-10

    bad_points = (*svg_points[:3], (svg_points[3][0] + 0.01, svg_points[3][1]))
    with pytest.raises(ValueError, match="held_out_residual_exceeded"):
        solve_marker_affine(markers, bad_points)
    with pytest.raises(ValueError, match="marker_radius_collision"):
        marker_svg_points(_svg(markers, collision=True), markers)
    duplicate_circles = "".join(
        f'<circle cx="{2 * marker.center[0] + 5:.9g}" '
        f'cy="{2 * marker.center[1] + 7:.9g}" r="{2 * marker.radius:.9g}"/>'
        for marker in markers
    )
    ambiguous_svg = _svg(markers).replace(
        b"</svg>",
        (
            '<g style="fill:#000000; fill-opacity:1; stroke:none;">'
            + duplicate_circles
            + "</g></svg>"
        ).encode(),
    )
    with pytest.raises(ValueError, match="marker_group_ambiguous"):
        marker_svg_points(ambiguous_svg, markers)
    unexpected_geometry = _svg(markers).replace(
        b"</g></g></svg>", b'<path d="M 1 1 L 2 2"/></g></g></svg>'
    )
    with pytest.raises(ValueError, match="marker_group_unexpected_geometry"):
        marker_svg_points(unexpected_geometry, markers)
    extent_changed = _svg(markers).replace(
        b'height="150mm" viewBox="0 0 200 150"',
        b'height="100mm" viewBox="0 0 200 100"',
    )
    with pytest.raises(ValueError, match="marker_altered_extent"):
        marker_svg_points(extent_changed, markers)
    with pytest.raises(ValueError, match="malformed_board"):
        inject_markers(board + " trailing", markers)


def test_marker_group_need_not_be_final_for_pilot_relation_4037() -> None:
    markers = marker_layout((10.0, 20.0, 110.0, 70.0))
    trailing_black_group = (
        b'<g style="fill:#000000; fill-opacity:1; stroke:none;">'
        b'<circle cx="190" cy="140" r="0.321"/></g></svg>'
    )
    svg = _svg(markers).replace(b"</svg>", trailing_black_group)
    points, details = marker_svg_points(svg, markers)
    matrix, validation = solve_marker_affine(markers, points)
    assert details["svg_group_circle_count"] == 4
    assert transform_point(matrix, markers[3].center) == pytest.approx(points[3])
    assert validation["held_out_residual_svg"] < 1e-10


def test_four_decimal_radius_quantization_for_pilot_relation_3404() -> None:
    markers = marker_layout((0.0, 0.0, 6.0, 6.0))
    circles = "".join(
        f'<circle cx="{marker.center[0] + 5:.9g}" cy="{marker.center[1] + 5:.9g}" '
        f'r="{marker.radius:.4f}"/>'
        for marker in markers
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="20mm" height="20mm" '
        'viewBox="0 0 20 20"><g style="fill:#000000; stroke:none;">' + circles + "</g></svg>"
    ).encode()
    points, parse_details = marker_svg_points(svg, markers)
    _, solve_details = solve_marker_affine(markers, points)
    validation = _validate_radius_affine_scale(markers, parse_details, solve_details)
    assert validation["scale_difference"] > 2e-4
    assert (
        validation["scale_difference"] < validation["scale_tolerance_from_svg_radius_quantization"]
    )


def test_marker_fallback_manifest_and_cli_are_explicit(tmp_path: Path) -> None:
    render = tmp_path / "render.png"
    render.write_bytes(b"receipt-bound-render")
    item = {
        "relation_id": "relation-1",
        "normalized_sha256": "11" * 32,
        "render_metadata_sha256": "22" * 32,
        "side": "F",
    }
    manifest = tmp_path / "marker-fallback.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": MARKER_FALLBACK_MANIFEST_VERSION,
                "fallback_policy": MARKER_FALLBACK_POLICY,
                "renderer": {
                    "artifact_contract": KICAD_APPIMAGE_ARTIFACT_CONTRACT,
                    "invocation_contract": KICAD_APPIMAGE_INVOCATION_CONTRACT,
                    "invocation_environment": KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
                    "appimage_sha256": PINNED_KICAD_APPIMAGE_SHA256,
                    "kicad_cli_version": PINNED_KICAD_CLI_VERSION,
                },
                "relations": [
                    {
                        **item,
                        "render_png_path": str(render),
                        "render_png_size_bytes": render.stat().st_size,
                        "render_png_sha256": sha256_file(render),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rows, renderer_identity = _read_marker_fallback_manifest(
        manifest, expected_sha256=sha256_file(manifest), work_items=[item]
    )
    assert set(rows) == {"relation-1"}
    assert renderer_identity == {
        "artifact_contract": KICAD_APPIMAGE_ARTIFACT_CONTRACT,
        "invocation_contract": KICAD_APPIMAGE_INVOCATION_CONTRACT,
        "invocation_environment": KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
        "appimage_sha256": PINNED_KICAD_APPIMAGE_SHA256,
        "kicad_cli_version": PINNED_KICAD_CLI_VERSION,
    }

    args = build_parser().parse_args(
        [
            "stage8",
            "run-shard",
            "--plan-directory",
            str(tmp_path / "plan"),
            "--shard-id",
            "0",
            "--project-root",
            str(tmp_path),
            "--output-directory",
            str(tmp_path / "out"),
            "--marker-transform-fallback-manifest",
            str(manifest),
            "--marker-transform-fallback-manifest-sha256",
            sha256_file(manifest),
            "--marker-transform-kicad-appimage",
            "/configured/kicad.AppImage",
        ]
    )
    assert args.marker_transform_fallback_manifest == manifest
    assert args.marker_transform_kicad_appimage == Path("/configured/kicad.AppImage")
    default_args = build_parser().parse_args(
        [
            "stage8",
            "run-shard",
            "--plan-directory",
            str(tmp_path / "plan"),
            "--shard-id",
            "0",
            "--project-root",
            str(tmp_path),
            "--output-directory",
            str(tmp_path / "default-out"),
        ]
    )
    assert default_args.marker_transform_fallback_manifest is None
    assert default_args.marker_transform_fallback_manifest_sha256 is None
    assert default_args.marker_transform_kicad_appimage is None

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["relations"][0]["side"] = "B"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="side_crosswalk_mismatch"):
        _read_marker_fallback_manifest(
            manifest, expected_sha256=sha256_file(manifest), work_items=[item]
        )
    payload["relations"][0]["side"] = "F"
    payload["renderer"]["invocation_environment"] = {"APPIMAGE_EXTRACT_AND_RUN": "0"}
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="invocation_environment_mismatch"):
        _read_marker_fallback_manifest(
            manifest, expected_sha256=sha256_file(manifest), work_items=[item]
        )


def test_appimage_identity_copy_and_kicad_cli_subcommand_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"\x7fELF\x02\x01\x01\x00AI\x02" + b"fake-self-contained-appimage"
    supplied = tmp_path / "fake-kicad.AppImage"
    supplied.write_bytes(payload)
    supplied.chmod(0o700)
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object):
        calls.append(command)
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        assert environment["APPIMAGE_EXTRACT_AND_RUN"] == "1"
        extract_tmpdir = Path(environment["TMPDIR"])
        assert extract_tmpdir.parent == Path("/tmp")
        assert extract_tmpdir.is_dir()
        assert not any(
            name.startswith("APPIMAGE_") and name != "APPIMAGE_EXTRACT_AND_RUN"
            for name in environment
        )
        copied = Path(command[0])
        assert copied != supplied
        assert copied.read_bytes() == payload
        assert command[1] == "kicad-cli"
        if command[2:] == ["--version"]:
            return marker_transform.subprocess.CompletedProcess(command, 0, stdout="10.0.3\n")
        output = Path(command[command.index("-o") + 1])
        output.write_bytes(b'<svg xmlns="http://www.w3.org/2000/svg"/>')
        return marker_transform.subprocess.CompletedProcess(command, 0, stdout=b"")

    monkeypatch.setenv("APPIMAGE_SILENT_INSTALL", "1")
    monkeypatch.setattr(marker_transform.subprocess, "run", fake_run)
    monkeypatch.setattr(
        marker_transform, "_render_dependencies", lambda: (None, None, None, {"test": "1"})
    )
    runtime = prepare_marker_runtime(
        supplied,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        expected_version="10.0.3",
        artifact_contract=KICAD_APPIMAGE_ARTIFACT_CONTRACT,
        invocation_contract=KICAD_APPIMAGE_INVOCATION_CONTRACT,
        invocation_environment=KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
    )
    runtime_root = tmp_path / "runtime"
    runtime_root.mkdir()
    copied = _write_runtime_appimage(runtime_root, runtime)
    board = tmp_path / "board.kicad_pcb"
    board.write_text("(kicad_pcb)")
    assert _export_svg(
        board=board,
        layers="Edge.Cuts,F.Mask,F.SilkS",
        destination=tmp_path / "out.svg",
        appimage=copied,
    ).startswith(b"<svg")
    assert calls[0][1:] == ["kicad-cli", "--version"]
    assert calls[1][1:4] == ["kicad-cli", "pcb", "export"]

    wrapper = tmp_path / "mutable-wrapper"
    wrapper.write_text('#!/bin/sh\nexec /mutable/AppDir/AppRun kicad-cli "$@"\n')
    wrapper.chmod(0o700)
    with pytest.raises(ValueError, match="renderer_not_appimage"):
        prepare_marker_runtime(
            wrapper,
            expected_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),
            expected_version="10.0.3",
            artifact_contract=KICAD_APPIMAGE_ARTIFACT_CONTRACT,
            invocation_contract=KICAD_APPIMAGE_INVOCATION_CONTRACT,
            invocation_environment=KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
        )


def test_exact_kicad_prototype_recovers_mismatch_without_source_write() -> None:
    pytest.importorskip("cairosvg")
    cv2 = pytest.importorskip("cv2")
    kicad_appimage = Path(
        "/opt/tools/apps/kicad-10.0.3/kicad-10.0.3-x86_64.AppImage"
    )
    if not kicad_appimage.is_file():
        pytest.skip("validated KiCad 10.0.3 AppImage is unavailable")
    fixture = Path(__file__).parents[1] / "fixtures" / "stage8"
    board_path = fixture / "kicad_b_side_asymmetric.kicad_pcb"
    original = board_path.read_bytes()
    normalized_sha256 = hashlib.sha256(original).hexdigest()
    executable_sha256 = hashlib.sha256(kicad_appimage.read_bytes()).hexdigest()
    assert executable_sha256 == PINNED_KICAD_APPIMAGE_SHA256
    runtime = prepare_marker_runtime(
        kicad_appimage,
        expected_sha256=executable_sha256,
        expected_version=PINNED_KICAD_CLI_VERSION,
        artifact_contract=KICAD_APPIMAGE_ARTIFACT_CONTRACT,
        invocation_contract=KICAD_APPIMAGE_INVOCATION_CONTRACT,
        invocation_environment=KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
    )

    cluster_tmpdir = Path(os.environ["TMPDIR"])
    assert cluster_tmpdir.is_dir()
    with tempfile.TemporaryDirectory(
        prefix="ecad-marker-extract-run-repeat-", dir=cluster_tmpdir
    ) as temporary:
        root = Path(temporary)
        appimage = _write_runtime_appimage(root, runtime)
        assert [_run_version(appimage) for _ in range(3)] == [PINNED_KICAD_CLI_VERSION] * 3
        copied_board = root / "receipt-board.kicad_pcb"
        copied_board.write_bytes(original)
        unmarked_svg = _export_svg(
            board=copied_board,
            layers="Edge.Cuts,B.Mask,B.SilkS",
            destination=root / "receipt.svg",
            appimage=appimage,
        )
        receipt_pixels, geometry = rasterize_boardfit(unmarked_svg, side="B")
        ok, encoded = cv2.imencode(".png", receipt_pixels)
        assert ok
        receipt_png = encoded.tobytes()
        metadata = {
            "schema_version": "unified-registration-render-metadata/v1",
            "normalized_subject_id": "fixture:B",
            "normalized_sha256": normalized_sha256,
            "side": "B",
            "render_policy": "mask_silk_edge_boardfit_v1",
            "layers": "Edge.Cuts,B.Mask,B.SilkS",
            "svg_sha256": hashlib.sha256(unmarked_svg).hexdigest(),
            **geometry,
        }
    assert not root.exists()

    # This fixture's frame is itself mil-quantized: the superseded exact gate refuses it,
    # the current default accepts it, and the marker fallback is what proves the default is
    # not merely lenient.
    with pytest.raises(ValueError, match="render_frame_edge_extrema_mismatch"):
        board_to_render_matrix(
            (0, 0, 40, 20),
            metadata,
            side="B",
            render_frame_tolerance_mm=RENDER_FRAME_EXACT_TOLERANCE_MM,
        )
    ordinary, ordinary_details = board_to_render_matrix((0, 0, 40, 20), metadata, side="B")
    assert max(abs(value) for value in ordinary_details["render_frame_extent_residual_mm"]) <= (
        RENDER_FRAME_MIL_TOLERANCE_MM
    )
    matrix, details = derive_marker_board_to_render_transform(
        board_bytes=original,
        normalized_sha256=normalized_sha256,
        board_bbox=(0, 0, 40, 20),
        metadata=metadata,
        render_metadata_sha256=hashlib.sha256(
            json.dumps(metadata, sort_keys=True).encode()
        ).hexdigest(),
        receipt_render_png=receipt_png,
        receipt_render_png_sha256=hashlib.sha256(receipt_png).hexdigest(),
        side="B",
        runtime=runtime,
    )
    assert board_path.read_bytes() == original
    # The cheap quantization-aware transform and the measured one are the same transform.
    for measured_row, ordinary_row in zip(matrix, ordinary, strict=True):
        assert measured_row == pytest.approx(ordinary_row, abs=1e-6)
    assert details["fallback_contract"] == MARKER_FALLBACK_CONTRACT
    assert details["unmarked_rerender_pixel_identity"] is True
    assert details["unmarked_rerender_metadata_identity"] is True
    assert details["marked_svg_extent_identity"] is True
    assert details["b_side_flip_count"] == 1
    assert details["marker_affine_validation"]["held_out_residual_svg"] < 1e-10
    assert all(value == value for row in matrix for value in row)
    assert "regenerated_unmarked_svg_sha256" not in details
    assert "marked_svg_sha256" not in details
    assert "kicad_cli_path_runtime" not in details
    assert details["renderer_provenance"] == {
        "artifact_contract": KICAD_APPIMAGE_ARTIFACT_CONTRACT,
        "invocation_contract": KICAD_APPIMAGE_INVOCATION_CONTRACT,
        "invocation_environment": KICAD_APPIMAGE_INVOCATION_ENVIRONMENT,
        "appimage_sha256": PINNED_KICAD_APPIMAGE_SHA256,
        "kicad_cli_version": PINNED_KICAD_CLI_VERSION,
        "render_library_versions": runtime.library_versions,
    }

    changed_pixels = receipt_pixels.copy()
    changed_pixels[0, 0] = 1
    ok, changed_encoded = cv2.imencode(".png", changed_pixels)
    assert ok
    changed_png = changed_encoded.tobytes()
    with pytest.raises(ValueError, match="rerender_pixel_mismatch"):
        derive_marker_board_to_render_transform(
            board_bytes=original,
            normalized_sha256=normalized_sha256,
            board_bbox=(0, 0, 40, 20),
            metadata=metadata,
            render_metadata_sha256=hashlib.sha256(
                json.dumps(metadata, sort_keys=True).encode()
            ).hexdigest(),
            receipt_render_png=changed_png,
            receipt_render_png_sha256=hashlib.sha256(changed_png).hexdigest(),
            side="B",
            runtime=runtime,
        )

def test_marker_rerender_plots_the_layers_the_frozen_receipt_actually_plotted() -> None:
    """The re-render must reproduce the frozen render, not a different recipe.
    A region-recovery render omits Edge.Cuts, because its outline was the untrusted thing.
    Re-rendering it with the edge layer set would draw an outline the frozen render never
    had, so decoded-pixel identity could never hold and the board would be refused for a
    reason that is an artefact of our own export.
    The layer set is derived from the receipt's render policy rather than taken from the
    receipt's own string, so a receipt whose layers disagree with its policy, or whose policy
    is unknown, is still refused.
    """
    edge = {"render_policy": "mask_silk_edge_boardfit_v1"}
    region = {"render_policy": "mask_silk_region_boardfit_v1"}
    assert _recipe_layers(edge, "F") == "Edge.Cuts,F.Mask,F.SilkS"
    assert _recipe_layers(edge, "B") == "Edge.Cuts,B.Mask,B.SilkS"
    assert _recipe_layers(region, "F") == "F.Mask,F.SilkS"
    assert _recipe_layers(region, "B") == "B.Mask,B.SilkS"
    for unknown in ({}, {"render_policy": "something_else_v1"}, {"render_policy": None}):
        with pytest.raises(
            ValueError, match="marker_fallback_receipt_metadata_contract_mismatch"
        ):
            _recipe_layers(unknown, "F")


def test_marker_v4_group_may_hold_earlier_same_style_items_but_not_trailing_ones() -> None:
    """Real corpus shape (e.g. stage7_relation_25b73334...): KiCad merged two 0.5-radius
    silk dots plotted just before User.1 into the markers' group. v3 refused the group;
    v4 accepts it because the markers are its last four children and nothing else has a
    marker radius; the held-out residual still validates the identification."""
    from ecad_corpus.stage8.marker_transform import MARKER_FALLBACK_CONTRACT

    assert MARKER_FALLBACK_CONTRACT == "stage8-marker-derived-render-transform/v4"
    markers = marker_layout((10.0, 20.0, 110.0, 70.0))
    group_open = b'<g style="fill:#000000; fill-opacity:1.0000; stroke:none;">'
    leading = group_open + b'<circle cx="30" cy="40" r="0.5"/><circle cx="60" cy="40" r="0.5"/>'
    svg = _svg(markers).replace(group_open, leading)
    points, details = marker_svg_points(svg, markers)
    matrix, validation = solve_marker_affine(markers, points)
    assert details["svg_group_circle_count"] == 6
    assert details["svg_group_extra_circles"] == 2
    assert validation["held_out_residual_svg"] < 1e-10
    # A preceding circle that has a marker radius is still refused as a collision.
    colliding = group_open + f'<circle cx="30" cy="40" r="{2 * markers[0].radius:.9g}"/>'.encode()
    with pytest.raises(ValueError, match="marker_radius_collision"):
        marker_svg_points(_svg(markers).replace(group_open, colliding), markers)
