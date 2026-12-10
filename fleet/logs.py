"""Logging setup: everything goes to logs/pipeline.log and to the console.
Rows are never logged, so driver names (personal data) never reach a log file."""
import logging

from fleet.config import LOGS


def setup_logging(level=logging.INFO):
    LOGS.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("fleet")
    if root.handlers:
        return root
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for h in (logging.FileHandler(LOGS / "pipeline.log"), logging.StreamHandler()):
        h.setFormatter(fmt)
        root.addHandler(h)
    return root
