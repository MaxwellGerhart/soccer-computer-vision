"""Training module for fine-tuning YOLO models."""

from .trainer import SoccerTrainer, train_model

__all__ = ["SoccerTrainer", "train_model"]
