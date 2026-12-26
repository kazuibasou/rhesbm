"""rhesbm: relational hyperevent stochastic blockmodels (RHE-SBMs) for temporal hypergraphs.

Paper: K. Nakajima, Relational Hyperevent Stochastic Blockmodels for Temporal Hypergraphs,
arXiv:2612.36675 (2026).
"""

__version__ = "0.1.0"

try:        # help(rhesbm) shows the guide for AI assistants (the same text as AGENTS.md of the repository)
    from importlib import resources as _resources
    __doc__ = (__doc__ or "") + "\n" + _resources.files(__name__).joinpath("AGENTS.md").read_text(encoding="utf-8")
except (OSError, ModuleNotFoundError):     # pragma: no cover
    pass

from .events import Events, Periods, read_events  # noqa: E402
from .statistics import STATISTICS  # noqa: E402
from .analysis import RHEM, RHESBM, Comparison, Result, analyze, compare  # noqa: E402
from .simulate import simulate  # noqa: E402

# The candidate half-lives of the paper for each type of data (None: no decay)
PAPER_HALF_LIVES = {
    "contact": ["1min", "3min", "10min", "30min", "1h", "3h", "1d", None],
    "email": ["1h", "3h", "1d", "3d", "1w", "1mo", "3mo", None],
    "tags": ["1d", "1w", "1mo", "3mo", "1y", None],
    "network_science": ["1y", "2y", "3y", "5y", "10y", None],
    "synthetic": ["3mo", "6mo", "1y", "2y", "3y", "5y", "10y", None],
}

__all__ = ["read_events", "analyze", "simulate", "RHEM", "RHESBM", "compare", "Events", "Periods", "Result",
           "Comparison", "STATISTICS", "PAPER_HALF_LIVES", "__version__"]
