"""Data annotation utilities for creating custom training datasets.

This module provides tools for:
- Extracting frames from match footage
- Converting annotation formats (COCO, VOC, YOLO)
- Frame sampling strategies
"""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from tqdm import tqdm


class AnnotationConverter:
    """Convert between different annotation formats.
    
    Supports:
    - YOLO format: <class_id> <x_center> <y_center> <width> <height> (normalized)
    - COCO format: JSON with image info and annotations
    - Pascal VOC format: XML with bounding boxes
    """
    
    # Custom class mapping for soccer
    CLASS_NAMES = ["player", "goalkeeper", "referee", "ball"]
    CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
    ID_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}
    
    def __init__(self, class_names: Optional[List[str]] = None):
        """Initialize converter with class names.
        
        Args:
            class_names: List of class names. Uses default soccer classes if None.
        """
        if class_names is not None:
            self.CLASS_NAMES = class_names
            self.CLASS_TO_ID = {name: i for i, name in enumerate(class_names)}
            self.ID_TO_CLASS = {i: name for i, name in enumerate(class_names)}
    
    def coco_to_yolo(
        self,
        coco_json_path: str,
        output_dir: str,
        copy_images: bool = True
    ) -> None:
        """Convert COCO format annotations to YOLO format.
        
        Args:
            coco_json_path: Path to COCO JSON annotation file.
            output_dir: Output directory for YOLO annotations.
            copy_images: Whether to copy images to output directory.
        """
        output_path = Path(output_dir)
        images_dir = output_path / "images"
        labels_dir = output_path / "labels"
        
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # Load COCO annotations
        with open(coco_json_path, "r") as f:
            coco_data = json.load(f)
        
        # Build image ID to filename mapping
        image_map = {img["id"]: img for img in coco_data["images"]}
        
        # Build category ID mapping
        cat_map = {cat["id"]: cat["name"] for cat in coco_data["categories"]}
        
        # Group annotations by image
        annotations_by_image = {}
        for ann in coco_data["annotations"]:
            img_id = ann["image_id"]
            if img_id not in annotations_by_image:
                annotations_by_image[img_id] = []
            annotations_by_image[img_id].append(ann)
        
        # Convert each image's annotations
        coco_dir = Path(coco_json_path).parent
        
        for img_id, img_info in tqdm(image_map.items(), desc="Converting"):
            img_width = img_info["width"]
            img_height = img_info["height"]
            img_filename = img_info["file_name"]
            
            # YOLO annotation filename
            label_filename = Path(img_filename).stem + ".txt"
            
            # Get annotations for this image
            annotations = annotations_by_image.get(img_id, [])
            
            # Convert to YOLO format
            yolo_annotations = []
            for ann in annotations:
                # COCO bbox format: [x, y, width, height] (absolute pixels)
                x, y, w, h = ann["bbox"]
                
                # Convert to YOLO format (normalized center coordinates)
                x_center = (x + w / 2) / img_width
                y_center = (y + h / 2) / img_height
                norm_width = w / img_width
                norm_height = h / img_height
                
                # Get class ID
                cat_name = cat_map.get(ann["category_id"], "player")
                class_id = self.CLASS_TO_ID.get(cat_name, 0)
                
                yolo_annotations.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} "
                    f"{norm_width:.6f} {norm_height:.6f}"
                )
            
            # Write YOLO annotation file
            with open(labels_dir / label_filename, "w") as f:
                f.write("\n".join(yolo_annotations))
            
            # Copy image if requested
            if copy_images:
                src_img = coco_dir / img_filename
                if src_img.exists():
                    import shutil
                    shutil.copy(src_img, images_dir / img_filename)
        
        print(f"✓ Converted {len(image_map)} images to YOLO format")
        print(f"  Output: {output_path}")
    
    def yolo_to_coco(
        self,
        images_dir: str,
        labels_dir: str,
        output_json: str
    ) -> None:
        """Convert YOLO format annotations to COCO format.
        
        Args:
            images_dir: Directory containing images.
            labels_dir: Directory containing YOLO label files.
            output_json: Output path for COCO JSON file.
        """
        images_path = Path(images_dir)
        labels_path = Path(labels_dir)
        
        coco_data = {
            "images": [],
            "annotations": [],
            "categories": [
                {"id": i, "name": name} 
                for i, name in enumerate(self.CLASS_NAMES)
            ]
        }
        
        annotation_id = 0
        
        # Process each image
        image_files = list(images_path.glob("*.jpg")) + \
                      list(images_path.glob("*.png")) + \
                      list(images_path.glob("*.jpeg"))
        
        for img_id, img_path in enumerate(tqdm(image_files, desc="Converting")):
            # Read image to get dimensions
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            height, width = img.shape[:2]
            
            # Add image info
            coco_data["images"].append({
                "id": img_id,
                "file_name": img_path.name,
                "width": width,
                "height": height
            })
            
            # Read YOLO label file
            label_path = labels_path / (img_path.stem + ".txt")
            if not label_path.exists():
                continue
            
            with open(label_path, "r") as f:
                lines = f.readlines()
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                norm_width = float(parts[3])
                norm_height = float(parts[4])
                
                # Convert to COCO format (absolute pixels)
                w = norm_width * width
                h = norm_height * height
                x = (x_center * width) - (w / 2)
                y = (y_center * height) - (h / 2)
                
                coco_data["annotations"].append({
                    "id": annotation_id,
                    "image_id": img_id,
                    "category_id": class_id,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0
                })
                annotation_id += 1
        
        # Write COCO JSON
        with open(output_json, "w") as f:
            json.dump(coco_data, f, indent=2)
        
        print(f"✓ Converted to COCO format: {output_json}")


def extract_frames_from_video(
    video_path: str,
    output_dir: str,
    sample_rate: int = 30,
    max_frames: Optional[int] = None,
    start_time: float = 0.0,
    end_time: Optional[float] = None,
    strategy: str = "uniform"
) -> List[str]:
    """Extract frames from video for annotation.
    
    Args:
        video_path: Path to input video file.
        output_dir: Directory to save extracted frames.
        sample_rate: Extract every N-th frame (for 'uniform' strategy).
        max_frames: Maximum number of frames to extract.
        start_time: Start time in seconds.
        end_time: End time in seconds (None for end of video).
        strategy: Sampling strategy ('uniform', 'random', 'keyframe').
        
    Returns:
        List of paths to extracted frame files.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    # Calculate frame range
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps) if end_time else total_frames
    end_frame = min(end_frame, total_frames)
    
    print(f"Video: {video_path}")
    print(f"  Duration: {duration:.2f}s, FPS: {fps:.2f}")
    print(f"  Extracting frames {start_frame} to {end_frame}")
    
    # Determine which frames to extract
    if strategy == "uniform":
        frame_indices = list(range(start_frame, end_frame, sample_rate))
    elif strategy == "random":
        num_samples = min(
            max_frames or (end_frame - start_frame) // sample_rate,
            end_frame - start_frame
        )
        frame_indices = sorted(random.sample(
            range(start_frame, end_frame), 
            num_samples
        ))
    elif strategy == "keyframe":
        # Simple keyframe detection based on frame differences
        frame_indices = _detect_keyframes(cap, start_frame, end_frame, sample_rate)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    # Limit number of frames
    if max_frames:
        frame_indices = frame_indices[:max_frames]
    
    # Extract frames
    extracted_paths = []
    video_name = Path(video_path).stem
    
    for idx in tqdm(frame_indices, desc="Extracting frames"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if not ret:
            continue
        
        # Save frame
        frame_filename = f"{video_name}_frame_{idx:06d}.jpg"
        frame_path = output_path / frame_filename
        cv2.imwrite(str(frame_path), frame)
        extracted_paths.append(str(frame_path))
    
    cap.release()
    
    print(f"✓ Extracted {len(extracted_paths)} frames to {output_path}")
    return extracted_paths


def _detect_keyframes(
    cap: cv2.VideoCapture,
    start_frame: int,
    end_frame: int,
    min_interval: int = 15
) -> List[int]:
    """Detect keyframes based on frame differences.
    
    Args:
        cap: OpenCV video capture object.
        start_frame: Starting frame index.
        end_frame: Ending frame index.
        min_interval: Minimum frames between keyframes.
        
    Returns:
        List of keyframe indices.
    """
    keyframes = [start_frame]
    prev_frame = None
    
    for idx in range(start_frame, end_frame, min_interval // 2):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if not ret:
            continue
        
        # Convert to grayscale for comparison
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 90))
        
        if prev_frame is not None:
            # Calculate frame difference
            diff = cv2.absdiff(prev_frame, gray)
            mean_diff = np.mean(diff)
            
            # Threshold for significant change
            if mean_diff > 20 and idx - keyframes[-1] >= min_interval:
                keyframes.append(idx)
        
        prev_frame = gray
    
    return keyframes


def create_empty_annotation(image_path: str, output_dir: str) -> str:
    """Create empty YOLO annotation file for an image.
    
    Useful for negative samples (images with no objects of interest).
    
    Args:
        image_path: Path to the image file.
        output_dir: Directory to save the annotation file.
        
    Returns:
        Path to the created annotation file.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    label_filename = Path(image_path).stem + ".txt"
    label_path = output_path / label_filename
    
    # Create empty file
    label_path.touch()
    
    return str(label_path)
