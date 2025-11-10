#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Colourizing Old B&W Images
File: cli.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-10
Updated: 2025-11-10
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Command-line interface entrypoint for the colourization project.

Usage:
python -m colorize_bw_images.cli single --input input.jpg --output output.jpg

Or, after installation:

colorize-bw-images single --input input.jpg --output output.jpg
=========================================================================================================
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .config import DEFAULT_MODEL_CONFIG, ModelConfig
from .model import ColorizationModel
from .pipeline import PipelineContext, colorize_folder, colorize_image_file


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="colorize-bw-images",
        description="Colourize black & white images using an OpenCV DNN model.",
    )

    parser.add_argument(
        "--prototxt",
        type=Path,
        default=None,
        help="Path to the colorization_deploy_v2.prototxt (defaults to models/).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to the colorization_release_v2.caffemodel (defaults to models/).",
    )
    parser.add_argument(
        "--points",
        type=Path,
        default=None,
        help="Path to the pts_in_hull.npy file (defaults to models/).",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        help="Sub-commands for single image or folder processing.",
    )

    # Single-image command
    single_parser = subparsers.add_parser(
        "single", help="Colourize a single image."
    )
    single_parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the input grayscale image.",
    )
    single_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path where the colourized image will be saved.",
    )

    # Folder command
    folder_parser = subparsers.add_parser(
        "folder", help="Colourize all images in a folder."
    )
    folder_parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing grayscale images.",
    )
    folder_parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where colourized images will be saved.",
    )
    folder_parser.add_argument(
        "--pattern",
        type=str,
        default="*.jpg",
        help="Glob pattern for input images (default: '*.jpg').",
    )

    return parser.parse_args()


def _build_config_from_args(args: argparse.Namespace) -> ModelConfig:
    if (
        args.prototxt is None
        and args.model is None
        and args.points is None
    ):
        return DEFAULT_MODEL_CONFIG

    prototxt = args.prototxt or DEFAULT_MODEL_CONFIG.prototxt_path
    model = args.model or DEFAULT_MODEL_CONFIG.model_path
    points = args.points or DEFAULT_MODEL_CONFIG.cluster_centers_path

    return ModelConfig(
        prototxt_path=prototxt,
        model_path=model,
        cluster_centers_path=points,
    )


def main() -> None:
    """Main CLI entrypoint."""
    args = _parse_args()
    config = _build_config_from_args(args)

    context = PipelineContext.from_config(config)
    model = context.model

    if args.command == "single":
        colorize_image_file(args.input, args.output, model)
    elif args.command == "folder":
        colorize_folder(args.input_dir, args.output_dir, args.pattern, model)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
