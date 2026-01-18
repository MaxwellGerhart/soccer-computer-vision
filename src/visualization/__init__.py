"""Professional broadcast-style visualization for soccer analysis.

Creates overlays similar to professional match broadcasts with:
- Ellipse markers under players' feet
- Player ID labels
- Speed and distance stats (when available)
- Team-colored indicators
"""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


# Team color schemes (BGR format)
TEAM_COLORS = {
    "team_1": {
        "ellipse": (255, 255, 255),      # White ellipse
        "label_bg": (50, 50, 50),         # Dark gray background
        "label_text": (255, 255, 255),    # White text
    },
    "team_2": {
        "ellipse": (0, 255, 0),           # Green ellipse
        "label_bg": (0, 100, 0),          # Dark green background
        "label_text": (255, 255, 255),    # White text
    },
    "referee": {
        "ellipse": (0, 255, 255),         # Yellow ellipse
        "label_bg": (0, 150, 150),        # Dark yellow background
        "label_text": (0, 0, 0),          # Black text
    },
    "goalkeeper": {
        "ellipse": (0, 165, 255),         # Orange ellipse
        "label_bg": (0, 100, 180),        # Dark orange background
        "label_text": (255, 255, 255),    # White text
    },
    "ball": {
        "marker": (0, 165, 255),          # Orange
        "indicator": (0, 255, 0),         # Green triangle
    },
    "default": {
        "ellipse": (255, 255, 255),
        "label_bg": (80, 80, 80),
        "label_text": (255, 255, 255),
    }
}


def draw_player_ellipse(
    frame: np.ndarray,
    center: Tuple[int, int],
    color: Tuple[int, int, int] = (255, 255, 255),
    axes: Tuple[int, int] = (25, 10),
    thickness: int = 2
) -> np.ndarray:
    """Draw an ellipse marker under a player.
    
    Args:
        frame: Input frame
        center: Center point (x, y) - typically foot position
        color: Ellipse color (BGR)
        axes: Ellipse axes (width, height)
        thickness: Line thickness
        
    Returns:
        Frame with ellipse drawn
    """
    cv2.ellipse(
        frame,
        center,
        axes,
        0,  # Angle
        0, 360,  # Start and end angle
        color,
        thickness,
        cv2.LINE_AA
    )
    return frame


def draw_player_label(
    frame: np.ndarray,
    position: Tuple[int, int],
    player_id: int,
    speed_kmh: Optional[float] = None,
    distance_m: Optional[float] = None,
    team: str = "default",
    show_stats: bool = True
) -> np.ndarray:
    """Draw a player ID label with optional stats.
    
    Args:
        frame: Input frame
        position: Label position (x, y)
        player_id: Player tracking ID
        speed_kmh: Current speed in km/h
        distance_m: Distance covered in meters
        team: Team identifier for coloring
        show_stats: Whether to show speed/distance
        
    Returns:
        Frame with label drawn
    """
    colors = TEAM_COLORS.get(team, TEAM_COLORS["default"])
    
    x, y = position
    
    # Draw ID box
    id_text = str(player_id)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    
    (text_w, text_h), baseline = cv2.getTextSize(id_text, font, font_scale, thickness)
    
    # ID box dimensions
    box_w = text_w + 10
    box_h = text_h + 8
    
    # Draw rounded rectangle for ID
    box_x = x - box_w // 2
    box_y = y - box_h
    
    # Background
    cv2.rectangle(
        frame,
        (box_x, box_y),
        (box_x + box_w, box_y + box_h),
        colors["label_bg"],
        -1,
        cv2.LINE_AA
    )
    
    # Border
    cv2.rectangle(
        frame,
        (box_x, box_y),
        (box_x + box_w, box_y + box_h),
        colors["ellipse"],
        1,
        cv2.LINE_AA
    )
    
    # ID text
    text_x = box_x + (box_w - text_w) // 2
    text_y = box_y + box_h - 5
    cv2.putText(
        frame, id_text, (text_x, text_y),
        font, font_scale, colors["label_text"],
        thickness, cv2.LINE_AA
    )
    
    # Draw stats below if available
    if show_stats and (speed_kmh is not None or distance_m is not None):
        stats_y = box_y + box_h + 12
        
        if speed_kmh is not None:
            speed_text = f"{speed_kmh:.2f} km/h"
            (sw, sh), _ = cv2.getTextSize(speed_text, font, 0.35, 1)
            cv2.putText(
                frame, speed_text,
                (x - sw // 2, stats_y),
                font, 0.35, (255, 255, 255),
                1, cv2.LINE_AA
            )
            stats_y += 12
        
        if distance_m is not None:
            dist_text = f"{distance_m:.2f} m"
            (dw, dh), _ = cv2.getTextSize(dist_text, font, 0.35, 1)
            cv2.putText(
                frame, dist_text,
                (x - dw // 2, stats_y),
                font, 0.35, (255, 255, 255),
                1, cv2.LINE_AA
            )
    
    return frame


def draw_ball_marker(
    frame: np.ndarray,
    center: Tuple[int, int],
    show_indicator: bool = True
) -> np.ndarray:
    """Draw ball marker with direction indicator.
    
    Args:
        frame: Input frame
        center: Ball center position
        show_indicator: Show triangle indicator
        
    Returns:
        Frame with ball marker
    """
    x, y = center
    colors = TEAM_COLORS["ball"]
    
    # Draw small circle for ball
    cv2.circle(frame, (x, y), 8, colors["marker"], 2, cv2.LINE_AA)
    
    # Draw triangle indicator below
    if show_indicator:
        triangle_pts = np.array([
            [x, y + 15],
            [x - 8, y + 28],
            [x + 8, y + 28]
        ], np.int32)
        cv2.fillPoly(frame, [triangle_pts], colors["indicator"], cv2.LINE_AA)
    
    return frame


def draw_broadcast_overlay(
    frame: np.ndarray,
    detections: Dict,
    player_stats: Optional[Dict] = None,
    show_stats: bool = False
) -> np.ndarray:
    """Draw professional broadcast-style overlay on frame.
    
    Args:
        frame: Input frame
        detections: Detection dictionary with players, ball, etc.
        player_stats: Optional dict mapping player_id to {speed, distance}
        show_stats: Whether to display speed/distance stats
        
    Returns:
        Annotated frame with broadcast overlay
    """
    annotated = frame.copy()
    player_stats = player_stats or {}
    
    # Calculate ellipse size based on frame resolution
    height, width = frame.shape[:2]
    ellipse_w = max(20, int(width * 0.015))
    ellipse_h = max(8, int(height * 0.012))
    
    # Draw players
    for i, player in enumerate(detections.get("players", [])):
        box = player["box"]
        x1, y1, x2, y2 = map(int, box)
        
        # Foot position (bottom center)
        foot_x = (x1 + x2) // 2
        foot_y = y2
        
        # Get player ID (use tracking ID if available, else detection index)
        player_id = player.get("track_id", i + 1)
        
        # Get team (for now alternate, later use team classification)
        # Simple heuristic: use x position to guess team
        team = "team_1" if foot_x < width // 2 else "team_2"
        colors = TEAM_COLORS.get(team, TEAM_COLORS["default"])
        
        # Draw ellipse at feet
        draw_player_ellipse(
            annotated,
            (foot_x, foot_y),
            color=colors["ellipse"],
            axes=(ellipse_w, ellipse_h)
        )
        
        # Get stats for this player
        stats = player_stats.get(player_id, {})
        speed = stats.get("speed")
        distance = stats.get("distance")
        
        # Draw label above ellipse
        label_y = foot_y - 5
        draw_player_label(
            annotated,
            (foot_x, label_y),
            player_id,
            speed_kmh=speed,
            distance_m=distance,
            team=team,
            show_stats=show_stats
        )
    
    # Draw goalkeepers
    for i, gk in enumerate(detections.get("goalkeepers", [])):
        box = gk["box"]
        x1, y1, x2, y2 = map(int, box)
        foot_x = (x1 + x2) // 2
        foot_y = y2
        
        gk_id = gk.get("track_id", 90 + i)  # GKs get IDs 90+
        colors = TEAM_COLORS["goalkeeper"]
        
        draw_player_ellipse(
            annotated,
            (foot_x, foot_y),
            color=colors["ellipse"],
            axes=(ellipse_w, ellipse_h)
        )
        
        draw_player_label(
            annotated,
            (foot_x, foot_y - 5),
            gk_id,
            team="goalkeeper",
            show_stats=False
        )
    
    # Draw referees
    for i, ref in enumerate(detections.get("referees", [])):
        box = ref["box"]
        x1, y1, x2, y2 = map(int, box)
        foot_x = (x1 + x2) // 2
        foot_y = y2
        
        colors = TEAM_COLORS["referee"]
        
        draw_player_ellipse(
            annotated,
            (foot_x, foot_y),
            color=colors["ellipse"],
            axes=(ellipse_w, ellipse_h)
        )
    
    # Draw ball
    ball = detections.get("ball")
    if ball is not None:
        box = ball["box"]
        x1, y1, x2, y2 = map(int, box)
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        draw_ball_marker(annotated, (center_x, center_y))
    
    return annotated


def draw_broadcast_overlay_roboflow(
    frame: np.ndarray,
    predictions: List[Dict],
    confidence_threshold: float = 0.5,
    player_counter: Optional[Dict] = None
) -> Tuple[np.ndarray, Dict]:
    """Draw broadcast overlay for Roboflow predictions.
    
    Args:
        frame: Input frame
        predictions: List of Roboflow prediction dicts
        confidence_threshold: Minimum confidence to display
        player_counter: Dict to track player positions for ID assignment
        
    Returns:
        Tuple of (annotated frame, updated player counter)
    """
    annotated = frame.copy()
    height, width = frame.shape[:2]
    
    if player_counter is None:
        player_counter = {"next_id": 1, "positions": {}}
    
    ellipse_w = max(20, int(width * 0.015))
    ellipse_h = max(8, int(height * 0.012))
    
    players = []
    referees = []
    ball = None
    
    # Categorize predictions
    for pred in predictions:
        if pred.get("confidence", 0) < confidence_threshold:
            continue
        
        cls_name = pred.get("class", "").lower()
        
        if cls_name in ["player", "person"]:
            players.append(pred)
        elif cls_name == "referee":
            referees.append(pred)
        elif cls_name == "ball":
            ball = pred
    
    # Draw players with IDs
    for i, player in enumerate(players):
        x = int(player.get("x", 0))
        y = int(player.get("y", 0))
        w = int(player.get("width", 0))
        h = int(player.get("height", 0))
        
        foot_x = x
        foot_y = y + h // 2
        
        # Simple ID assignment based on order (real tracking in Phase 2)
        player_id = i + 1
        
        # Team assignment (simple heuristic for now)
        team = "team_1" if foot_x < width // 2 else "team_2"
        colors = TEAM_COLORS.get(team, TEAM_COLORS["default"])
        
        draw_player_ellipse(
            annotated,
            (foot_x, foot_y),
            color=colors["ellipse"],
            axes=(ellipse_w, ellipse_h)
        )
        
        draw_player_label(
            annotated,
            (foot_x, foot_y - 5),
            player_id,
            team=team,
            show_stats=False
        )
    
    # Draw referees
    for ref in referees:
        x = int(ref.get("x", 0))
        y = int(ref.get("y", 0))
        h = int(ref.get("height", 0))
        
        foot_x = x
        foot_y = y + h // 2
        
        colors = TEAM_COLORS["referee"]
        draw_player_ellipse(
            annotated,
            (foot_x, foot_y),
            color=colors["ellipse"],
            axes=(ellipse_w, ellipse_h)
        )
    
    # Draw ball
    if ball:
        bx = int(ball.get("x", 0))
        by = int(ball.get("y", 0))
        draw_ball_marker(annotated, (bx, by))
    
    return annotated, player_counter
