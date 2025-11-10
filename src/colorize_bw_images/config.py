#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Colourizing Old B&W Images
File: config.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-10
Updated: 2025-11-10
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Configuration utilities and dataclasses used across the project.

Usage:
from colorize_bw_images.config import ModelConfig, DEFAULT_MODEL_CONFIG
=========================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the colourization model and resources."""

    prototxt_path: Path
    model_path: Path
    cluster_centers_path: Path

    def validate(self) -> None:
        """Validate that all required files exist.

        Raises
        ------
        FileNotFoundError
            If any configured path does not exist.
        """
        for p in (self.prototxt_path, self.model_path, self.cluster_centers_path):
            if not p.is_file():
                raise FileNotFoundError(f"Required model file not found: {p}")


def _default_models_dir() -> Path:
    """Return the default models directory (repo-local `models/`)."""
    return Path(__file__).resolve().parents[2] / "models"


DEFAULT_MODEL_CONFIG = ModelConfig(
    prototxt_path=_default_models_dir() / "colorization_deploy_v2.prototxt",
    model_path=_default_models_dir() / "colorization_release_v2.caffemodel",
    cluster_centers_path=_default_models_dir() / "pts_in_hull.npy",
)
