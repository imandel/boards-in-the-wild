"""Command-line interface for ecad-corpus."""

from ecad_corpus.catalog import CatalogRunPlan

from .catalog_plan import CatalogPlanError, build_catalog_plan
from .main import build_parser, main

__all__ = [
    "CatalogRunPlan",
    "CatalogPlanError",
    "build_catalog_plan",
    "build_parser",
    "main",
]
