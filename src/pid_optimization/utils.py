"""General utilities: configuration loading, logging, paths, seeding."""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path) -> dict:
    """Load a YAML configuration file and return it as a dictionary."""
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration file {config_path} did not contain a mapping.")
    return cfg


def resolve_path(path: str | Path) -> Path:
    """Resolve *path* relative to the project root unless already absolute."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dir(path: str | Path) -> Path:
    """Create directory (including parents) if needed and return it as Path."""
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> np.random.Generator:
    """Seed all random sources (python, numpy global) and return a Generator.

    Used for reproducible experiments; individual optimizers create their own
    Generator from the same seed so that their behaviour is reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def get_logger(name: str, log_file: str | Path | None = None,
               level: int = logging.INFO) -> logging.Logger:
    """Return a structured logger writing to console and optionally a file."""
    logger = logging.getLogger(name)
    if logger.handlers:  # already configured
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        ensure_dir(Path(log_file).parent)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger