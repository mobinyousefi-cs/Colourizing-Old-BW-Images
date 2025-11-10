#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Basic smoke tests to verify that the package imports correctly.
"""

from __future__ import annotations


def test_import_package() -> None:
    import colorize_bw_images  # noqa: F401


def test_import_cli_main() -> None:
    from colorize_bw_images.cli import main  # noqa: F401
