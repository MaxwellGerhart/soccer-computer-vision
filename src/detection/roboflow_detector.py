"""Roboflow-based detection for soccer analysis.

Uses Roboflow's hosted inference API for football player detection.
Uses direct REST API calls (no SDK required) for Python 3.13+ compatibility.
"""

import base64
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import numpy as np
import requests


class RoboflowDetector:
    """Soccer detector using Roboflow's inference API."""
    
    def __init__(
        self,
        api_key: str = "ekttbTZODsjOq84p6LYp",
        model_id: str = "football-players-detection-3zvbc/1",
        api_url: str = "https://detect.roboflow.com",
        confidence: float = 0.5
    ):
        """Initialize Roboflow detector.
        
        Args:
            api_key: Roboflow API key
            model_id: Model ID in format "project/version"
            api_url: Roboflow API URL
            confidence: Confidence threshold
        """
        self.api_key = api_key
        self.model_id = model_id
        self.api_url = api_url
        self.confidence = confidence
        
        print(f"✓ RoboflowDetector initialized")
        print(f"  Model: {model_id}")
        print(f"  Confidence: {confidence}")
    
    def detect_image(self, image: Union[str, Path, np.ndarray]) -> Dict:
        """Run detection on a single image.
        
        Args:
            image: Image path or numpy array
            
        Returns:
            Detection results dictionary
        """
        # Convert image to base64
        if isinstance(image, np.ndarray):
            # Encode numpy array to base64
            _, buffer = cv2.imencode('.jpg', image)
            img_base64 = base64.b64encode(buffer).decode('utf-8')
        else:
            # Read file and encode to base64
            with open(str(image), 'rb') as f:
                img_base64 = base64.b64encode(f.read()).decode('utf-8')
        
        # Make API request
        url = f"{self.api_url}/{self.model_id}"
        params = {
            "api_key": self.api_key,
            "confidence": int(self.confidence * 100)
        }
        
        response = requests.post(
            url,
            params=params,
            data=img_base64,
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        
        if response.status_code != 200:
            print(f"API Error: {response.status_code} - {response.text}")
            return {"predictions": []}
        
        return response.json()
    
    def detect_video(
        self,
        video_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        show: bool = False,
        max_frames: Optional[int] = None,
        skip_frames: int = 1,
        use_broadcast_style: bool = True
    ) -> Dict:
        """Process video with Roboflow detection.
        
        Args:
            video_path: Path to input video
            output_path: Path for output video (optional)
            show: Show live preview
            max_frames: Limit frames to process
            skip_frames: Process every N-th frame (default 1 = all frames)
            use_broadcast_style: Use professional broadcast overlay style
            
        Returns:
            Statistics dictionary
        """
        from tqdm import tqdm
        
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frames_to_process = total_frames // skip_frames
        if max_frames:
            frames_to_process = min(frames_to_process, max_frames)
        
        print(f"\nProcessing: {video_path.name}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Total frames: {total_frames}")
        print(f"  Frames to process: {frames_to_process}")
        
        # Setup output video
        writer = None
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_fps = fps / skip_frames
            writer = cv2.VideoWriter(str(output_path), fourcc, output_fps, (width, height))
        
        # Stats
        stats = {
            "frames_processed": 0,
            "total_detections": 0,
            "detections_by_class": {}
        }
        
        pbar = tqdm(total=frames_to_process, desc="Processing")
        frame_count = 0
        processed_count = 0
        
        while cap.isOpened() and processed_count < frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames if needed
            if frame_count % skip_frames != 0:
                frame_count += 1
                continue
            
            # Run detection
            result = self.detect_image(frame)
            
            # Parse and draw detections
            if use_broadcast_style:
                from src.visualization import draw_broadcast_overlay_roboflow
                frame_annotated, _ = draw_broadcast_overlay_roboflow(
                    frame.copy(),
                    result.get("predictions", []),
                    confidence_threshold=self.confidence
                )
            else:
                frame_annotated = self._draw_detections(frame.copy(), result)
            
            # Update stats
            stats["frames_processed"] += 1
            if "predictions" in result:
                for pred in result["predictions"]:
                    if pred.get("confidence", 0) >= self.confidence:
                        stats["total_detections"] += 1
                        cls_name = pred.get("class", "unknown")
                        stats["detections_by_class"][cls_name] = \
                            stats["detections_by_class"].get(cls_name, 0) + 1
            
            # Write output
            if writer:
                writer.write(frame_annotated)
            
            # Show preview
            if show:
                cv2.imshow("Roboflow Detection", frame_annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
            processed_count += 1
            pbar.update(1)
            pbar.set_postfix({
                k: v for k, v in stats["detections_by_class"].items()
            })
        
        pbar.close()
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        
        # Print summary
        print(f"\n✓ Processing complete!")
        print(f"  Frames processed: {stats['frames_processed']}")
        print(f"  Total detections: {stats['total_detections']}")
        for cls_name, count in stats["detections_by_class"].items():
            print(f"  {cls_name}: {count}")
        if output_path:
            print(f"  Output saved to: {output_path}")
        
        return stats
    
    def _draw_detections(self, frame: np.ndarray, result: Dict) -> np.ndarray:
        """Draw detection boxes on frame.
        
        Args:
            frame: Input frame
            result: Roboflow detection result
            
        Returns:
            Annotated frame
        """
        # Color map for classes
        colors = {
            "player": (255, 0, 0),       # Blue
            "ball": (0, 165, 255),       # Orange
            "goalkeeper": (0, 255, 0),   # Green
            "referee": (0, 255, 255),    # Yellow
            "person": (255, 0, 0),       # Blue
        }
        default_color = (128, 128, 128)
        
        if "predictions" not in result:
            return frame
        
        for pred in result["predictions"]:
            confidence = pred.get("confidence", 0)
            if confidence < self.confidence:
                continue
            
            # Get bounding box (Roboflow uses center format)
            x_center = pred.get("x", 0)
            y_center = pred.get("y", 0)
            width = pred.get("width", 0)
            height = pred.get("height", 0)
            
            # Convert to corner format
            x1 = int(x_center - width / 2)
            y1 = int(y_center - height / 2)
            x2 = int(x_center + width / 2)
            y2 = int(y_center + height / 2)
            
            cls_name = pred.get("class", "unknown")
            color = colors.get(cls_name.lower(), default_color)
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{cls_name} {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(
                frame, 
                (x1, y1 - label_size[1] - 10), 
                (x1 + label_size[0], y1), 
                color, 
                -1
            )
            cv2.putText(
                frame, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
            )
        
        return frame
