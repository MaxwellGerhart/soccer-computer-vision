"""Inference module for running detection on videos and images."""

from .batch_processor import VideoProcessor, frame_generator

__all__ = ["VideoProcessor", "frame_generator"]
