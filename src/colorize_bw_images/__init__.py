#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Colourizing Old B&W Images
File: __init__.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-10
Updated: 2025-11-10
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Package initialization for the colorize_bw_images module.

This file exposes high-level convenience functions and metadata.

Usage:
from colorize_bw_images import __version__, colorize_image_file
=========================================================================================================
"""

from __future__ import annotations

from .pipeline import colorize_image_file

__all__ = ["__version__", "colorize_image_file"]

__version__ = "0.1.0"
