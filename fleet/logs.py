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
    h = logging.FileHandler(LOGS / "pipeline.log")
    h.setFormatter(fmt)
    root.addHandler(h)
    if not any(isinstance(x, logging.StreamHandler) for x in logging.getLogger().handlers):
        console = logging.StreamHandler()  # Prefect already prints to the console when it runs
        console.setFormatter(fmt)
        root.addHandler(console)
    return root
