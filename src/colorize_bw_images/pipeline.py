#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Colourizing Old B&W Images
File: pipeline.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-10
Updated: 2025-11-10
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
High-level pipeline functions for colourizing single images or folders.

Usage:
from pathlib import Path
from colorize_bw_images.config import DEFAULT_MODEL_CONFIG
from colorize_bw_images.model import ColorizationModel
from colorize_bw_images.pipeline import colorize_image_file

model = ColorizationModel.from_config(DEFAULT_MODEL_CONFIG)
colorize_image_file(Path("input.jpg"), Path("output.jpg"), model)
=========================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import ModelConfig
from .image_io import load_image, save_image
from .model import ColorizationModel


@dataclass
class PipelineContext:
    """Context object holding shared objects for the colourization pipeline."""

    config: ModelConfig
    model: ColorizationModel

    @classmethod
    def from_config(cls, config: ModelConfig) -> "PipelineContext":
        """Initialize both config and model."""
        model = ColorizationModel.from_config(config)
        return cls(config=config, model=model)


def colorize_image_file(
    input_path: Path,
    output_path: Path,
    model: ColorizationModel,
) -> None:
    """Colourize a single image file and save the result.

    Parameters
    ----------
    input_path:
        Path to the input grayscale image.
    output_path:
        Path where the colourized image will be written.
    model:
        Initialized ColorizationModel instance.
    """
    img = load_image(input_path)
    colorized = model.colorize(img)
    save_image(output_path, colorized)


def iter_images(input_dir: Path, pattern: str) -> Iterable[Path]:
    """Yield image paths in a directory matching a glob pattern.

    Parameters
    ----------
    input_dir:
        Directory to search.
    pattern:
        Glob pattern (e.g. '*.jpg').

    Yields
    ------
    Path
        Paths to images.
    """
    yield from input_dir.glob(pattern)


def colorize_folder(
    input_dir: Path,
    output_dir: Path,
    pattern: str,
    model: ColorizationModel,
) -> None:
    """Colourize all images in a folder.

    Parameters
    ----------
    input_dir:
        Directory containing grayscale images.
    output_dir:
        Directory to save colourized images.
    pattern:
        Glob pattern for images (e.g. '*.png').
    model:
        Initialized ColorizationModel instance.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    for img_path in iter_images(input_dir, pattern):
        rel_name = img_path.name
        out_path = output_dir / rel_name
        colorize_image_file(img_path, out_path, model)
