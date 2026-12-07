"""Fail-closed canonical Stage 8 component corpus slice."""

from .coco import CocoRefusal, build_reviewed_coco
from .geometry import parse_component_geometry
from .pipeline import build_stage8_plan, family_groups, merge_stage8_shards, run_stage8_shard
from .transforms import (
    board_svg_affine_to_render_matrix,
    board_to_render_matrix,
    project_polygon,
)

__all__ = [
    "CocoRefusal",
    "board_to_render_matrix",
    "board_svg_affine_to_render_matrix",
    "build_reviewed_coco",
    "build_stage8_plan",
    "family_groups",
    "merge_stage8_shards",
    "parse_component_geometry",
    "project_polygon",
    "run_stage8_shard",
]
