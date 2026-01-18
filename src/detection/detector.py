"""YOLO-based Soccer Detection Module.

This module provides the core detection functionality using YOLO models
for identifying players, goalkeepers, referees, and the ball.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config import CONFIG


class SoccerDetector:
    """YOLO-based detector for soccer/football match analysis.
    
    This class handles:
    - Loading pre-trained or fine-tuned YOLO models
    - Running inference on images/frames
    - Filtering detections by class (person, sports ball)
    - Post-processing results for downstream tasks
    
    Attributes:
        model: The loaded YOLO model instance.
        device: The device (cuda/cpu) for inference.
        confidence: Confidence threshold for detections.
        iou_threshold: IOU threshold for NMS.
    """
    
    # COCO class IDs for relevant objects
    PERSON_CLASS_ID = 0
    SPORTS_BALL_CLASS_ID = 32
    
    # Custom class mapping after fine-tuning
    CUSTOM_CLASSES = {
        0: "player",
        1: "goalkeeper", 
        2: "referee",
        3: "ball"
    }
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence: float = 0.5,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
        img_size: int = 1280
    ):
        """Initialize the Soccer Detector.
        
        Args:
            model_path: Path to YOLO weights. If None, uses config default.
            confidence: Confidence threshold for detections.
            iou_threshold: IOU threshold for Non-Maximum Suppression.
            device: Device for inference ('cuda', 'cpu'). Auto-detects if None.
            img_size: Input image size for inference.
        """
        # Get settings from config if not provided
        model_config = CONFIG.get("model", {})
        
        self.confidence = confidence or model_config.get("confidence", 0.5)
        self.iou_threshold = iou_threshold or model_config.get("iou_threshold", 0.45)
        self.img_size = img_size or model_config.get("img_size", 1280)
        
        # Set device
        if device is None:
            device = model_config.get("device", "cuda")
        self.device = device if torch.cuda.is_available() else "cpu"
        
        # Load model
        if model_path is None:
            model_name = model_config.get("name", "yolov8m")
            # Use pre-trained model if no custom weights specified
            model_path = f"{model_name}.pt"
        
        self.model = self._load_model(model_path)
        self.is_custom_model = self._check_if_custom_model()
        
        print(f"✓ SoccerDetector initialized on {self.device}")
        print(f"  Model: {model_path}")
        print(f"  Confidence: {self.confidence}, IOU: {self.iou_threshold}")
    
    def _load_model(self, model_path: str) -> YOLO:
        """Load YOLO model from path.
        
        Args:
            model_path: Path to model weights or model name.
            
        Returns:
            Loaded YOLO model.
        """
        model = YOLO(model_path)
        model.to(self.device)
        return model
    
    def _check_if_custom_model(self) -> bool:
        """Check if the loaded model is custom-trained.
        
        Returns:
            True if custom model, False if pre-trained COCO model.
        """
        # Check number of classes - COCO has 80, custom might have 4
        num_classes = len(self.model.names)
        return num_classes != 80
    
    def detect(
        self,
        frame: np.ndarray,
        classes: Optional[List[int]] = None,
        verbose: bool = False
    ) -> Dict:
        """Run detection on a single frame.
        
        Args:
            frame: Input image as numpy array (BGR format).
            classes: List of class IDs to filter. None for all classes.
            verbose: Whether to print detection info.
            
        Returns:
            Dictionary containing:
                - boxes: Bounding boxes [x1, y1, x2, y2]
                - scores: Confidence scores
                - class_ids: Class IDs
                - class_names: Class names
                - players: Filtered player detections
                - ball: Ball detection (if found)
        """
        # Run inference
        results = self.model.predict(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            classes=classes,
            verbose=verbose,
            device=self.device
        )
        
        # Parse results
        result = results[0]
        boxes = result.boxes
        
        # Extract detection data
        if len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy().astype(int)
            class_names = [self.model.names[int(c)] for c in class_ids]
        else:
            xyxy = np.array([])
            scores = np.array([])
            class_ids = np.array([])
            class_names = []
        
        # Build detection dictionary
        detections = {
            "boxes": xyxy,
            "scores": scores,
            "class_ids": class_ids,
            "class_names": class_names,
            "players": [],
            "goalkeepers": [],
            "referees": [],
            "ball": None
        }
        
        # Categorize detections
        detections = self._categorize_detections(detections)
        
        return detections
    
    def _categorize_detections(self, detections: Dict) -> Dict:
        """Categorize detections by type.
        
        Args:
            detections: Raw detection dictionary.
            
        Returns:
            Updated detection dictionary with categorized objects.
        """
        for i, (box, score, class_id, class_name) in enumerate(zip(
            detections["boxes"],
            detections["scores"],
            detections["class_ids"],
            detections["class_names"]
        )):
            detection = {
                "id": i,
                "box": box,
                "score": float(score),
                "class_id": int(class_id),
                "class_name": class_name
            }
            
            if self.is_custom_model:
                # Custom model classes
                if class_name == "player":
                    detections["players"].append(detection)
                elif class_name == "goalkeeper":
                    detections["goalkeepers"].append(detection)
                elif class_name == "referee":
                    detections["referees"].append(detection)
                elif class_name == "ball":
                    detections["ball"] = detection
            else:
                # Pre-trained COCO model
                if class_id == self.PERSON_CLASS_ID:
                    # All persons are treated as players for now
                    detections["players"].append(detection)
                elif class_id == self.SPORTS_BALL_CLASS_ID:
                    detections["ball"] = detection
        
        return detections
    
    def detect_batch(
        self,
        frames: List[np.ndarray],
        classes: Optional[List[int]] = None
    ) -> List[Dict]:
        """Run detection on a batch of frames.
        
        Args:
            frames: List of input images as numpy arrays.
            classes: List of class IDs to filter.
            
        Returns:
            List of detection dictionaries, one per frame.
        """
        # Run batch inference
        results = self.model.predict(
            frames,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            classes=classes,
            verbose=False,
            device=self.device
        )
        
        # Parse each result
        all_detections = []
        for result in results:
            boxes = result.boxes
            
            if len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                scores = boxes.conf.cpu().numpy()
                class_ids = boxes.cls.cpu().numpy().astype(int)
                class_names = [self.model.names[int(c)] for c in class_ids]
            else:
                xyxy = np.array([])
                scores = np.array([])
                class_ids = np.array([])
                class_names = []
            
            detections = {
                "boxes": xyxy,
                "scores": scores,
                "class_ids": class_ids,
                "class_names": class_names,
                "players": [],
                "goalkeepers": [],
                "referees": [],
                "ball": None
            }
            
            detections = self._categorize_detections(detections)
            all_detections.append(detections)
        
        return all_detections
    
    def get_soccer_classes(self) -> List[int]:
        """Get relevant class IDs for soccer detection.
        
        Returns:
            List of class IDs to filter for soccer analysis.
        """
        if self.is_custom_model:
            # All custom classes are relevant
            return list(range(len(self.model.names)))
        else:
            # COCO classes: person and sports ball
            return [self.PERSON_CLASS_ID, self.SPORTS_BALL_CLASS_ID]


def create_detector(**kwargs) -> SoccerDetector:
    """Factory function to create a SoccerDetector instance.
    
    Args:
        **kwargs: Arguments to pass to SoccerDetector constructor.
        
    Returns:
        Initialized SoccerDetector instance.
    """
    return SoccerDetector(**kwargs)
