#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Colourizing Old B&W Images
File: model.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-10
Updated: 2025-11-10
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
OpenCV DNN colourization model wrapper.

This module exposes a high-level ColorizationModel class that encapsulates:
- loading the pre-trained Caffe model
- attaching the cluster centers (pts_in_hull)
- performing forward inference to colorize grayscale images

Usage:
from colorize_bw_images.config import DEFAULT_MODEL_CONFIG
from colorize_bw_images.model import ColorizationModel

model = ColorizationModel.from_config(DEFAULT_MODEL_CONFIG)
color_bgr = model.colorize(gray_or_bgr_image)
=========================================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import ModelConfig


@dataclass
class ColorizationModel:
    """Wrapper around the OpenCV DNN-based colourization network."""

    net: cv2.dnn_Net
    input_size: int = 224

    @classmethod
    def from_config(cls, config: ModelConfig) -> "ColorizationModel":
        """Create and initialize the model from a ModelConfig.

        Parameters
        ----------
        config:
            Configuration containing the paths to the prototxt, caffemodel
            and cluster center numpy file.

        Returns
        -------
        ColorizationModel
            Initialized model ready for inference.
        """
        config.validate()

        net = cv2.dnn.readNetFromCaffe(
            str(config.prototxt_path),
            str(config.model_path),
        )

        pts_in_hull = np.load(str(config.cluster_centers_path))
        # pts_in_hull has shape (313, 2) => transpose and reshape
        pts = pts_in_hull.transpose().reshape(2, 313, 1, 1).astype("float32")

        class8_id = net.getLayerId("class8_ab")
        conv8_id = net.getLayerId("conv8_313_rh")

        class8 = net.getLayer(class8_id)
        conv8 = net.getLayer(conv8_id)

        class8.blobs = [pts]
        conv8.blobs = [np.full((1, 313), 2.606, dtype="float32")]

        return cls(net=net)

    def colorize(self, image_bgr_or_gray: np.ndarray) -> np.ndarray:
        """Colorize a grayscale or BGR image.

        Parameters
        ----------
        image_bgr_or_gray:
            Input image as a NumPy array (OpenCV style).
            - Can be single-channel (grayscale) or 3-channel (BGR).

        Returns
        -------
        np.ndarray
            Colorized image in BGR format with the same spatial size
            as the input image.
        """
        if image_bgr_or_gray.ndim == 2 or image_bgr_or_gray.shape[2] == 1:
            # Grayscale -> BGR
            image_bgr = cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_GRAY2BGR)
        else:
            image_bgr = image_bgr_or_gray.copy()

        # Convert to Lab
        image_lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2Lab)
        L_channel = image_lab[:, :, 0]  # (H, W)

        h, w = L_channel.shape[:2]
        resized_L = cv2.resize(L_channel, (self.input_size, self.input_size))
        resized_L = resized_L.astype("float32") / 255.0
        resized_L -= 0.5
        resized_L *= 2.0

        # Prepare input blob: shape (1, 1, H, W)
        blob = cv2.dnn.blobFromImage(resized_L)
        self.net.setInput(blob)

        ab_decoded = self.net.forward()[0, :, :, :]  # (2, H, W) => (2, 56, 56)
        ab_decoded = cv2.resize(
            ab_decoded.transpose(1, 2, 0), (w, h)
        )  # -> (H, W, 2)

        # Reconstruct Lab image
        L_channel = L_channel.astype("float32")
        Lab_out = np.zeros((h, w, 3), dtype="float32")
        Lab_out[:, :, 0] = L_channel
        Lab_out[:, :, 1:] = ab_decoded * 128.0

        # Lab -> BGR
        bgr_out = cv2.cvtColor(Lab_out, cv2.COLOR_Lab2BGR)
        bgr_out = np.clip(bgr_out, 0, 255).astype("uint8")

        return bgr_out

    def colorize_batch(
        self, images: list[np.ndarray]
    ) -> list[np.ndarray]:
        """Colorize a batch of images.

        This is a simple loop-based implementation; for large batches,
        you may want to implement a more efficient pipeline.

        Parameters
        ----------
        images:
            List of images in BGR or grayscale.

        Returns
        -------
        list[np.ndarray]
            List of colourized BGR images.
        """
        return [self.colorize(img) for img in images]
