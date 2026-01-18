"""Main entry point for Soccer Computer Vision project.

This CLI provides commands for:
- Running detection on videos/images
- Training custom models
- Extracting frames for annotation
- Processing batch video files

Usage:
    python main.py detect --video path/to/video.mp4
    python main.py train --data data/dataset.yaml
    python main.py extract --video path/to/video.mp4 --output frames/
"""

import sys
from pathlib import Path

import click

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIG


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """Soccer Computer Vision - AI-Powered Football Analytics System.
    
    Phase 1: Object Detection & Custom Training
    """
    pass


@cli.command()
@click.option("--video", "-v", type=click.Path(exists=True), help="Input video path")
@click.option("--image", "-i", type=click.Path(exists=True), help="Input image path")
@click.option("--model", "-m", default=None, help="Path to model weights")
@click.option("--output", "-o", default="outputs", help="Output directory")
@click.option("--confidence", "-c", default=0.5, help="Confidence threshold")
@click.option("--show", is_flag=True, help="Show live preview")
@click.option("--save/--no-save", default=True, help="Save output video/image")
@click.option("--broadcast/--boxes", default=True, help="Use broadcast style (ellipses) or boxes")
def detect(video, image, model, output, confidence, show, save, broadcast):
    """Run object detection on video or image.
    
    Examples:
        python main.py detect --video match.mp4
        python main.py detect --image frame.jpg --show
        python main.py detect --video match.mp4 --boxes  # Use bounding boxes
    """
    from src.detection import SoccerDetector, draw_detections
    from src.inference import VideoProcessor
    import cv2
    
    # Initialize detector
    detector = SoccerDetector(
        model_path=model,
        confidence=confidence
    )
    
    if video:
        # Process video
        processor = VideoProcessor(
            detector=detector,
            output_dir=output,
            broadcast_style=broadcast
        )
        processor.save_output = save
        processor.show_preview = show
        
        stats = processor.process_video(video)
        
        click.echo(f"\n✓ Processed {stats['frames_processed']} frames")
        click.echo(f"  Players detected: {stats['players_detected']}")
        click.echo(f"  Ball detections: {stats['ball_detections']}")
        
    elif image:
        # Process single image
        img = cv2.imread(image)
        if img is None:
            click.echo(f"Error: Could not read image: {image}", err=True)
            return
        
        detections = detector.detect(img)
        
        if broadcast:
            from src.visualization import draw_broadcast_overlay
            annotated = draw_broadcast_overlay(img, detections)
        else:
            annotated = draw_detections(img, detections)
        
        click.echo(f"Detected {len(detections['players'])} players")
        if detections['ball']:
            click.echo("Ball detected!")
        
        if save:
            output_path = Path(output)
            output_path.mkdir(parents=True, exist_ok=True)
            output_file = output_path / f"detected_{Path(image).name}"
            cv2.imwrite(str(output_file), annotated)
            click.echo(f"Saved: {output_file}")
        
        if show:
            cv2.imshow("Detection Result", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        click.echo("Error: Provide --video or --image", err=True)


@cli.command()
@click.option("--data", "-d", required=True, type=click.Path(exists=True), 
              help="Dataset YAML configuration")
@click.option("--model", "-m", default="yolov8m.pt", help="Base model for fine-tuning")
@click.option("--epochs", "-e", default=100, help="Training epochs")
@click.option("--batch", "-b", default=16, help="Batch size")
@click.option("--img-size", default=640, help="Input image size")
@click.option("--name", "-n", default=None, help="Experiment name")
@click.option("--resume", is_flag=True, help="Resume from last checkpoint")
def train(data, model, epochs, batch, img_size, name, resume):
    """Train/fine-tune YOLO model on soccer dataset.
    
    Examples:
        python main.py train --data data/dataset.yaml --epochs 100
        python main.py train --data data/dataset.yaml --model yolov8l.pt --batch 8
    """
    from src.training import SoccerTrainer
    
    trainer = SoccerTrainer(base_model=model)
    trainer.load_model()
    
    results = trainer.train(
        data_yaml=data,
        epochs=epochs,
        batch_size=batch,
        img_size=img_size,
        name=name,
        resume=resume
    )
    
    click.echo("\n✓ Training complete!")


@cli.command()
@click.option("--video", "-v", required=True, type=click.Path(exists=True),
              help="Input video path")
@click.option("--output", "-o", required=True, help="Output directory for frames")
@click.option("--rate", "-r", default=30, help="Extract every N-th frame")
@click.option("--max-frames", default=None, type=int, help="Maximum frames to extract")
@click.option("--strategy", type=click.Choice(["uniform", "random", "keyframe"]),
              default="uniform", help="Sampling strategy")
def extract(video, output, rate, max_frames, strategy):
    """Extract frames from video for annotation.
    
    Examples:
        python main.py extract --video match.mp4 --output frames/ --rate 30
        python main.py extract --video match.mp4 --output frames/ --strategy keyframe
    """
    from src.data import extract_frames_from_video
    
    paths = extract_frames_from_video(
        video_path=video,
        output_dir=output,
        sample_rate=rate,
        max_frames=max_frames,
        strategy=strategy
    )
    
    click.echo(f"\n✓ Extracted {len(paths)} frames to {output}")


@cli.command()
@click.option("--images", "-i", required=True, type=click.Path(exists=True),
              help="Images directory")
@click.option("--labels", "-l", required=True, type=click.Path(exists=True),
              help="Labels directory")
@click.option("--output", "-o", required=True, help="Output directory")
@click.option("--train-ratio", default=0.8, help="Training set ratio")
@click.option("--val-ratio", default=0.15, help="Validation set ratio")
@click.option("--test-ratio", default=0.05, help="Test set ratio")
def split(images, labels, output, train_ratio, val_ratio, test_ratio):
    """Split dataset into train/val/test sets.
    
    Examples:
        python main.py split --images data/images --labels data/labels --output data/split
    """
    from src.data import split_dataset, create_dataset_yaml
    
    counts = split_dataset(
        images_dir=images,
        labels_dir=labels,
        output_dir=output,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio
    )
    
    # Create dataset YAML
    yaml_path = Path(output) / "dataset.yaml"
    create_dataset_yaml(output, str(yaml_path))
    
    click.echo(f"\n✓ Dataset split complete!")
    click.echo(f"  Train: {counts['train']}")
    click.echo(f"  Val: {counts['val']}")
    click.echo(f"  Test: {counts['test']}")


@cli.command()
@click.option("--weights", "-w", required=True, type=click.Path(exists=True),
              help="Model weights path")
@click.option("--data", "-d", type=click.Path(exists=True),
              help="Dataset YAML for validation")
def validate(weights, data):
    """Validate trained model on test set.
    
    Examples:
        python main.py validate --weights runs/train/exp/weights/best.pt --data data/dataset.yaml
    """
    from src.training import SoccerTrainer
    
    trainer = SoccerTrainer()
    metrics = trainer.validate(data_yaml=data, weights=weights)
    
    click.echo("\n✓ Validation Results:")
    for name, value in metrics.items():
        click.echo(f"  {name}: {value:.4f}")


@cli.command()
@click.option("--weights", "-w", required=True, type=click.Path(exists=True),
              help="Model weights path")
@click.option("--format", "-f", default="onnx",
              type=click.Choice(["onnx", "torchscript", "tflite", "tensorrt"]),
              help="Export format")
def export(weights, format):
    """Export trained model to deployment format.
    
    Examples:
        python main.py export --weights best.pt --format onnx
    """
    from src.training import SoccerTrainer
    
    trainer = SoccerTrainer()
    export_path = trainer.export(weights=weights, format=format)
    
    click.echo(f"\n✓ Model exported to: {export_path}")


@cli.command()
@click.option("--video", "-v", type=click.Path(exists=True), help="Input video path")
@click.option("--image", "-i", type=click.Path(exists=True), help="Input image path")
@click.option("--output", "-o", default="outputs", help="Output directory")
@click.option("--confidence", "-c", default=0.5, help="Confidence threshold")
@click.option("--show", is_flag=True, help="Show live preview")
@click.option("--max-frames", default=None, type=int, help="Max frames to process")
@click.option("--skip-frames", default=1, type=int, help="Process every N-th frame")
@click.option("--api-key", default="ekttbTZODsjOq84p6LYp", help="Roboflow API key")
@click.option("--model-id", default="football-players-detection-3zvbc/1", help="Roboflow model ID")
def roboflow(video, image, output, confidence, show, max_frames, skip_frames, api_key, model_id):
    """Run detection using Roboflow's hosted model.
    
    Examples:
        python main.py roboflow --video match.mp4 --show
        python main.py roboflow --image frame.jpg
        python main.py roboflow --video match.mp4 --skip-frames 5
    """
    from src.detection.roboflow_detector import RoboflowDetector
    import cv2
    
    detector = RoboflowDetector(
        api_key=api_key,
        model_id=model_id,
        confidence=confidence
    )
    
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if video:
        video_path = Path(video)
        output_path = output_dir / f"{video_path.stem}_roboflow.mp4"
        detector.detect_video(
            video_path,
            output_path=output_path,
            show=show,
            max_frames=max_frames,
            skip_frames=skip_frames
        )
    elif image:
        image_path = Path(image)
        result = detector.detect_image(image_path)
        
        # Load and annotate image
        img = cv2.imread(str(image_path))
        img_annotated = detector._draw_detections(img, result)
        
        output_path = output_dir / f"{image_path.stem}_roboflow{image_path.suffix}"
        cv2.imwrite(str(output_path), img_annotated)
        
        click.echo(f"\n✓ Detection complete!")
        click.echo(f"  Output saved to: {output_path}")
        if "predictions" in result:
            click.echo(f"  Detections: {len(result['predictions'])}")
        
        if show:
            cv2.imshow("Roboflow Detection", img_annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        click.echo("Error: Provide --video or --image", err=True)


if __name__ == "__main__":
    cli()
