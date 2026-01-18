"""Batch inference for processing high-resolution match footage.

This module provides optimized batch processing for:
- 4K video footage
- Multiple video files
- Frame-by-frame analysis with progress tracking
"""

import os
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from config import CONFIG
from src.detection import SoccerDetector, draw_detections


class VideoProcessor:
    """Batch processor for soccer match video footage.
    
    Handles:
    - High-resolution video (up to 4K)
    - Batch frame processing for GPU efficiency
    - Output video generation with annotations
    - Frame-by-frame result storage
    """
    
    def __init__(
        self,
        detector: Optional[SoccerDetector] = None,
        batch_size: int = 8,
        output_dir: str = "outputs",
        broadcast_style: bool = True
    ):
        """Initialize the video processor.
        
        Args:
            detector: SoccerDetector instance. Creates new one if None.
            batch_size: Number of frames to process in each batch.
            output_dir: Directory for output files.
            broadcast_style: Use professional broadcast overlay (ellipses + IDs).
        """
        self.detector = detector or SoccerDetector()
        self.batch_size = batch_size
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.broadcast_style = broadcast_style
        
        # Inference config
        inference_config = CONFIG.get("inference", {})
        self.save_output = inference_config.get("save_output", True)
        self.show_preview = inference_config.get("show_preview", False)
        self.codec = inference_config.get("codec", "mp4v")
    
    def process_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        skip_frames: int = 1,
        show_progress: bool = True
    ) -> Dict:
        """Process a video file with object detection.
        
        Args:
            video_path: Path to input video.
            output_path: Path for output video. Auto-generated if None.
            start_frame: Starting frame index.
            end_frame: Ending frame index. None for entire video.
            skip_frames: Process every N-th frame.
            show_progress: Whether to show progress bar.
            
        Returns:
            Dictionary with processing statistics.
        """
        video_path = Path(video_path)
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        end_frame = end_frame or total_frames
        end_frame = min(end_frame, total_frames)
        
        print(f"\nProcessing: {video_path.name}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Frames: {start_frame} to {end_frame}")
        
        # Set up output video writer
        writer = None
        if self.save_output and output_path is not None:
            output_path = Path(output_path)
        elif self.save_output:
            output_path = self.output_dir / f"{video_path.stem}_detected.mp4"
        
        if self.save_output:
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            output_fps = fps / skip_frames
            writer = cv2.VideoWriter(
                str(output_path), fourcc, output_fps, (width, height)
            )
        
        # Processing statistics
        stats = {
            "total_frames": 0,
            "frames_processed": 0,
            "total_detections": 0,
            "players_detected": 0,
            "ball_detections": 0,
            "all_detections": []
        }
        
        # Set starting position
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Process frames in batches
        frame_buffer = []
        frame_indices = []
        
        frame_range = range(start_frame, end_frame, skip_frames)
        progress = tqdm(frame_range, desc="Processing", disable=not show_progress)
        
        for frame_idx in progress:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret:
                break
            
            frame_buffer.append(frame)
            frame_indices.append(frame_idx)
            
            # Process batch when full
            if len(frame_buffer) >= self.batch_size:
                self._process_batch(
                    frame_buffer, frame_indices, writer, stats
                )
                frame_buffer = []
                frame_indices = []
                
                # Update progress bar
                progress.set_postfix({
                    "players": stats["players_detected"],
                    "ball": stats["ball_detections"]
                })
        
        # Process remaining frames
        if frame_buffer:
            self._process_batch(frame_buffer, frame_indices, writer, stats)
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        
        if self.show_preview:
            cv2.destroyAllWindows()
        
        # Print summary
        print(f"\n✓ Processing complete!")
        print(f"  Frames processed: {stats['frames_processed']}")
        print(f"  Total detections: {stats['total_detections']}")
        print(f"  Players detected: {stats['players_detected']}")
        print(f"  Ball detections: {stats['ball_detections']}")
        
        if self.save_output:
            print(f"  Output saved to: {output_path}")
        
        return stats
    
    def _process_batch(
        self,
        frames: List[np.ndarray],
        indices: List[int],
        writer: Optional[cv2.VideoWriter],
        stats: Dict
    ) -> None:
        """Process a batch of frames.
        
        Args:
            frames: List of frames to process.
            indices: Frame indices.
            writer: Video writer for output.
            stats: Statistics dictionary to update.
        """
        # Run batch detection
        detections_list = self.detector.detect_batch(frames)
        
        for frame, frame_idx, detections in zip(frames, indices, detections_list):
            stats["total_frames"] += 1
            stats["frames_processed"] += 1
            stats["total_detections"] += len(detections["boxes"])
            stats["players_detected"] += len(detections["players"])
            
            if detections["ball"] is not None:
                stats["ball_detections"] += 1
            
            # Store detection for this frame
            stats["all_detections"].append({
                "frame_idx": frame_idx,
                "detections": detections
            })
            
            # Draw annotations
            if self.broadcast_style:
                from src.visualization import draw_broadcast_overlay
                annotated = draw_broadcast_overlay(frame, detections)
            else:
                annotated = draw_detections(frame, detections)
            
            # Write output frame
            if writer:
                writer.write(annotated)
            
            # Show preview
            if self.show_preview:
                cv2.imshow("Soccer Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    
    def process_directory(
        self,
        input_dir: str,
        output_dir: Optional[str] = None,
        video_extensions: Tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv"),
        **kwargs
    ) -> Dict[str, Dict]:
        """Process all videos in a directory.
        
        Args:
            input_dir: Directory containing videos.
            output_dir: Output directory. Uses self.output_dir if None.
            video_extensions: Video file extensions to process.
            **kwargs: Additional arguments for process_video.
            
        Returns:
            Dictionary mapping video names to their stats.
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir) if output_dir else self.output_dir
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find video files
        video_files = []
        for ext in video_extensions:
            video_files.extend(input_path.glob(f"*{ext}"))
            video_files.extend(input_path.glob(f"*{ext.upper()}"))
        
        print(f"Found {len(video_files)} videos in {input_dir}")
        
        all_stats = {}
        for video_file in video_files:
            output_file = output_path / f"{video_file.stem}_detected.mp4"
            
            try:
                stats = self.process_video(
                    str(video_file),
                    str(output_file),
                    **kwargs
                )
                all_stats[video_file.name] = stats
            except Exception as e:
                print(f"Error processing {video_file.name}: {e}")
                all_stats[video_file.name] = {"error": str(e)}
        
        return all_stats


def frame_generator(
    video_path: str,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    skip_frames: int = 1
) -> Generator[Tuple[int, np.ndarray], None, None]:
    """Generator that yields frames from a video.
    
    Args:
        video_path: Path to video file.
        start_frame: Starting frame index.
        end_frame: Ending frame index.
        skip_frames: Yield every N-th frame.
        
    Yields:
        Tuple of (frame_index, frame).
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_frame = end_frame or total_frames
    end_frame = min(end_frame, total_frames)
    
    try:
        for frame_idx in range(start_frame, end_frame, skip_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if not ret:
                break
            
            yield frame_idx, frame
    finally:
        cap.release()
