"""YOLO model training for soccer/football detection.

This module handles:
- Fine-tuning pre-trained YOLO models on custom soccer data
- Training configuration management
- Model evaluation and checkpoint saving
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from ultralytics import YOLO

from config import CONFIG


class SoccerTrainer:
    """Trainer for fine-tuning YOLO on soccer detection.
    
    Handles training configuration, model fine-tuning, and evaluation
    for detecting players, goalkeepers, referees, and the ball.
    
    Attributes:
        model: The YOLO model to train.
        config: Training configuration dictionary.
    """
    
    def __init__(
        self,
        base_model: str = "yolov8m.pt",
        config: Optional[Dict[str, Any]] = None
    ):
        """Initialize the trainer.
        
        Args:
            base_model: Path to pre-trained model or model name.
            config: Training configuration. Uses defaults if None.
        """
        self.base_model = base_model
        self.config = config or CONFIG.get("training", {})
        self.model = None
        self.results = None
        
        # Set up device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"✓ SoccerTrainer initialized on {self.device}")
    
    def load_model(self, model_path: Optional[str] = None) -> YOLO:
        """Load the base model for training.
        
        Args:
            model_path: Path to model weights. Uses base_model if None.
            
        Returns:
            Loaded YOLO model.
        """
        model_path = model_path or self.base_model
        self.model = YOLO(model_path)
        print(f"✓ Loaded model: {model_path}")
        return self.model
    
    def train(
        self,
        data_yaml: str,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        img_size: Optional[int] = None,
        project: str = "runs/train",
        name: Optional[str] = None,
        resume: bool = False,
        **kwargs
    ) -> Any:
        """Train the model on the soccer dataset.
        
        Args:
            data_yaml: Path to dataset YAML configuration.
            epochs: Number of training epochs.
            batch_size: Training batch size.
            img_size: Input image size.
            project: Project directory for saving results.
            name: Experiment name. Auto-generated if None.
            resume: Whether to resume from last checkpoint.
            **kwargs: Additional training arguments.
            
        Returns:
            Training results object.
        """
        if self.model is None:
            self.load_model()
        
        # Get training parameters
        epochs = epochs or self.config.get("epochs", 100)
        batch_size = batch_size or self.config.get("batch_size", 16)
        img_size = img_size or self.config.get("img_size", 640)
        
        # Generate experiment name
        if name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            name = f"soccer_detection_{timestamp}"
        
        print(f"\n{'='*50}")
        print(f"Starting training: {name}")
        print(f"  Dataset: {data_yaml}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Image size: {img_size}")
        print(f"  Device: {self.device}")
        print(f"{'='*50}\n")
        
        # Training arguments
        train_args = {
            "data": data_yaml,
            "epochs": epochs,
            "batch": batch_size,
            "imgsz": img_size,
            "project": project,
            "name": name,
            "device": self.device,
            "patience": self.config.get("patience", 50),
            "save_period": self.config.get("save_period", 10),
            "workers": self.config.get("workers", 8),
            "pretrained": self.config.get("pretrained", True),
            "resume": resume,
            # Augmentation settings for sports
            "hsv_h": 0.015,  # Hue augmentation
            "hsv_s": 0.7,    # Saturation augmentation
            "hsv_v": 0.4,    # Value augmentation
            "degrees": 0.0,  # No rotation (pitch should stay level)
            "translate": 0.1,
            "scale": 0.5,
            "flipud": 0.0,   # No vertical flip
            "fliplr": 0.5,   # Horizontal flip OK
            "mosaic": 1.0,
            "mixup": 0.1,
        }
        
        # Override with any additional kwargs
        train_args.update(kwargs)
        
        # Start training
        self.results = self.model.train(**train_args)
        
        print(f"\n✓ Training complete!")
        print(f"  Results saved to: {project}/{name}")
        
        return self.results
    
    def validate(
        self,
        data_yaml: Optional[str] = None,
        weights: Optional[str] = None,
        batch_size: int = 16,
        img_size: int = 640
    ) -> Dict:
        """Validate the model on the validation set.
        
        Args:
            data_yaml: Path to dataset YAML configuration.
            weights: Path to model weights. Uses current model if None.
            batch_size: Validation batch size.
            img_size: Input image size.
            
        Returns:
            Validation metrics dictionary.
        """
        if weights:
            model = YOLO(weights)
        elif self.model:
            model = self.model
        else:
            raise ValueError("No model loaded. Call load_model() or provide weights.")
        
        val_args = {
            "batch": batch_size,
            "imgsz": img_size,
            "device": self.device,
        }
        
        if data_yaml:
            val_args["data"] = data_yaml
        
        results = model.val(**val_args)
        
        # Extract key metrics
        metrics = {
            "mAP50": float(results.box.map50),
            "mAP50-95": float(results.box.map),
            "precision": float(results.box.mp),
            "recall": float(results.box.mr),
        }
        
        print(f"\nValidation Results:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def export(
        self,
        weights: Optional[str] = None,
        format: str = "onnx",
        img_size: int = 640,
        **kwargs
    ) -> str:
        """Export the trained model to different formats.
        
        Args:
            weights: Path to model weights.
            format: Export format ('onnx', 'torchscript', 'tflite', etc.).
            img_size: Input image size for export.
            **kwargs: Additional export arguments.
            
        Returns:
            Path to exported model.
        """
        if weights:
            model = YOLO(weights)
        elif self.model:
            model = self.model
        else:
            raise ValueError("No model loaded.")
        
        export_path = model.export(format=format, imgsz=img_size, **kwargs)
        print(f"✓ Model exported to: {export_path}")
        
        return export_path


def train_model(
    data_yaml: str,
    base_model: str = "yolov8m.pt",
    epochs: int = 100,
    batch_size: int = 16,
    img_size: int = 640,
    **kwargs
) -> Any:
    """Convenience function to train a model.
    
    Args:
        data_yaml: Path to dataset YAML configuration.
        base_model: Pre-trained model to fine-tune.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        img_size: Input image size.
        **kwargs: Additional training arguments.
        
    Returns:
        Training results.
    """
    trainer = SoccerTrainer(base_model=base_model)
    trainer.load_model()
    return trainer.train(
        data_yaml=data_yaml,
        epochs=epochs,
        batch_size=batch_size,
        img_size=img_size,
        **kwargs
    )
