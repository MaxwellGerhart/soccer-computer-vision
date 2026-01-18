"""Utility functions for detection visualization and filtering."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# Color scheme for different entity types (BGR format)
COLORS = {
    "player": (0, 255, 0),       # Green
    "goalkeeper": (0, 255, 255),  # Yellow
    "referee": (0, 0, 255),       # Red
    "ball": (255, 0, 0),          # Blue
    "person": (0, 255, 0),        # Green (COCO)
    "sports ball": (255, 0, 0),   # Blue (COCO)
    "default": (128, 128, 128)    # Gray
}


def draw_detections(
    frame: np.ndarray,
    detections: Dict,
    show_labels: bool = True,
    show_confidence: bool = True,
    line_thickness: int = 2
) -> np.ndarray:
    """Draw bounding boxes and labels on frame.
    
    Args:
        frame: Input image (BGR format).
        detections: Detection dictionary from SoccerDetector.
        show_labels: Whether to show class labels.
        show_confidence: Whether to show confidence scores.
        line_thickness: Thickness of bounding box lines.
        
    Returns:
        Annotated frame with drawn detections.
    """
    annotated = frame.copy()
    
    # Draw all detections
    for i, (box, score, class_name) in enumerate(zip(
        detections["boxes"],
        detections["scores"],
        detections["class_names"]
    )):
        x1, y1, x2, y2 = map(int, box)
        
        # Get color for this class
        color = COLORS.get(class_name, COLORS["default"])
        
        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thickness)
        
        # Draw label
        if show_labels or show_confidence:
            label_parts = []
            if show_labels:
                label_parts.append(class_name)
            if show_confidence:
                label_parts.append(f"{score:.2f}")
            label = " ".join(label_parts)
            
            # Get text size for background
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            
            # Draw label background
            cv2.rectangle(
                annotated,
                (x1, y1 - text_height - 10),
                (x1 + text_width + 5, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated,
                label,
                (x1 + 2, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
    
    return annotated


def draw_player_markers(
    frame: np.ndarray,
    detections: Dict,
    marker_radius: int = 20,
    show_id: bool = True
) -> np.ndarray:
    """Draw circular markers under players' feet.
    
    Args:
        frame: Input image (BGR format).
        detections: Detection dictionary from SoccerDetector.
        marker_radius: Radius of the circular marker.
        show_id: Whether to show player ID.
        
    Returns:
        Annotated frame with player markers.
    """
    annotated = frame.copy()
    
    # Draw markers for players
    for i, player in enumerate(detections.get("players", [])):
        box = player["box"]
        x1, y1, x2, y2 = map(int, box)
        
        # Calculate foot position (bottom center of bbox)
        foot_x = (x1 + x2) // 2
        foot_y = y2
        
        # Draw ellipse marker (looks like circle on ground due to perspective)
        cv2.ellipse(
            annotated,
            (foot_x, foot_y),
            (marker_radius, marker_radius // 2),
            0, 0, 360,
            COLORS["player"],
            2
        )
        
        if show_id:
            cv2.putText(
                annotated,
                str(i),
                (foot_x - 5, foot_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                COLORS["player"],
                2
            )
    
    # Draw ball marker
    ball = detections.get("ball")
    if ball is not None:
        box = ball["box"]
        x1, y1, x2, y2 = map(int, box)
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        cv2.circle(annotated, (center_x, center_y), 10, COLORS["ball"], 2)
    
    return annotated


def filter_detections(
    detections: Dict,
    min_confidence: float = 0.5,
    min_area: int = 500,
    max_area: Optional[int] = None,
    roi: Optional[Tuple[int, int, int, int]] = None
) -> Dict:
    """Filter detections by various criteria.
    
    Args:
        detections: Detection dictionary from SoccerDetector.
        min_confidence: Minimum confidence threshold.
        min_area: Minimum bounding box area.
        max_area: Maximum bounding box area (None for no limit).
        roi: Region of interest (x1, y1, x2, y2) to filter detections.
        
    Returns:
        Filtered detection dictionary.
    """
    if len(detections["boxes"]) == 0:
        return detections
    
    # Create mask for valid detections
    mask = np.ones(len(detections["boxes"]), dtype=bool)
    
    # Filter by confidence
    mask &= detections["scores"] >= min_confidence
    
    # Filter by area
    boxes = detections["boxes"]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    mask &= areas >= min_area
    if max_area is not None:
        mask &= areas <= max_area
    
    # Filter by ROI
    if roi is not None:
        rx1, ry1, rx2, ry2 = roi
        centers_x = (boxes[:, 0] + boxes[:, 2]) / 2
        centers_y = (boxes[:, 1] + boxes[:, 3]) / 2
        mask &= (centers_x >= rx1) & (centers_x <= rx2)
        mask &= (centers_y >= ry1) & (centers_y <= ry2)
    
    # Apply mask
    filtered = {
        "boxes": detections["boxes"][mask],
        "scores": detections["scores"][mask],
        "class_ids": detections["class_ids"][mask],
        "class_names": [n for n, m in zip(detections["class_names"], mask) if m],
        "players": [],
        "goalkeepers": [],
        "referees": [],
        "ball": None
    }
    
    # Re-categorize filtered detections
    for i, (box, score, class_id, class_name) in enumerate(zip(
        filtered["boxes"],
        filtered["scores"],
        filtered["class_ids"],
        filtered["class_names"]
    )):
        detection = {
            "id": i,
            "box": box,
            "score": float(score),
            "class_id": int(class_id),
            "class_name": class_name
        }
        
        if class_name in ["player", "person"]:
            filtered["players"].append(detection)
        elif class_name == "goalkeeper":
            filtered["goalkeepers"].append(detection)
        elif class_name == "referee":
            filtered["referees"].append(detection)
        elif class_name in ["ball", "sports ball"]:
            filtered["ball"] = detection
    
    return filtered


def get_detection_centers(detections: Dict) -> np.ndarray:
    """Extract center points from detections.
    
    Args:
        detections: Detection dictionary.
        
    Returns:
        Array of center points with shape (N, 2).
    """
    if len(detections["boxes"]) == 0:
        return np.array([])
    
    boxes = detections["boxes"]
    centers_x = (boxes[:, 0] + boxes[:, 2]) / 2
    centers_y = (boxes[:, 1] + boxes[:, 3]) / 2
    
    return np.column_stack([centers_x, centers_y])


def get_foot_positions(detections: Dict) -> np.ndarray:
    """Extract foot positions (bottom center of bboxes) from detections.
    
    Args:
        detections: Detection dictionary.
        
    Returns:
        Array of foot positions with shape (N, 2).
    """
    if len(detections["boxes"]) == 0:
        return np.array([])
    
    boxes = detections["boxes"]
    foot_x = (boxes[:, 0] + boxes[:, 2]) / 2
    foot_y = boxes[:, 3]  # Bottom of bbox
    
    return np.column_stack([foot_x, foot_y])
