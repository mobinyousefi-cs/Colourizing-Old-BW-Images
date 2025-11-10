#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Colourizing Old B&W Images
File: image_io.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-10
Updated: 2025-11-10
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Utility functions for image loading and saving.

Usage:
from colorize_bw_images.image_io import load_image, save_image
=========================================================================================================
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: Path) -> np.ndarray:
    """Load an image from disk in BGR format.

    Parameters
    ----------
    path:
        Path to the input image.

    Returns
    -------
    np.ndarray
        Loaded image in BGR format.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the image cannot be decoded.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")

    return img


def save_image(path: Path, image_bgr: np.ndarray) -> None:
    """Save a BGR image to disk.

    Parameters
    ----------
    path:
        Output file path.
    image_bgr:
        Image array in BGR format.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(path), image_bgr)
    if not success:
        raise ValueError(f"Failed to write image: {path}")
