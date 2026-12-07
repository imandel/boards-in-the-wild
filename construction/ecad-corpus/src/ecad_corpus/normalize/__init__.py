"""CAD normalization planning and bounded smoke execution."""

from .census import CensusSummary, run_deferred_prefix_census
from .composition import CompositionSummary, compose_normalization_version
from .context_probe import run_altium_context_probe
from .pcbrnd_rescue import PcbRndRescuePlanSummary, build_pcbrnd_rescue_plan
from .planning import SmokeMatrixSummary, build_smoke_matrix
from .routing import CadRoute, route_cad_signature
from .runner import SmokeRunSummary, run_smoke_matrix

__all__ = [
    "CadRoute",
    "CensusSummary",
    "CompositionSummary",
    "PcbRndRescuePlanSummary",
    "SmokeMatrixSummary",
    "SmokeRunSummary",
    "build_pcbrnd_rescue_plan",
    "compose_normalization_version",
    "build_smoke_matrix",
    "route_cad_signature",
    "run_altium_context_probe",
    "run_deferred_prefix_census",
    "run_smoke_matrix",
]
