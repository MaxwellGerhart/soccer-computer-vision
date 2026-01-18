"""Dataset creation and management utilities for YOLO training."""

import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml


def create_dataset_yaml(
    dataset_dir: str,
    output_path: str,
    class_names: Optional[List[str]] = None,
    train_path: str = "train/images",
    val_path: str = "val/images",
    test_path: Optional[str] = None
) -> str:
    """Create YOLO dataset configuration YAML file.
    
    Args:
        dataset_dir: Root directory of the dataset.
        output_path: Path to save the dataset.yaml file.
        class_names: List of class names. Uses soccer defaults if None.
        train_path: Relative path to training images.
        val_path: Relative path to validation images.
        test_path: Relative path to test images (optional).
        
    Returns:
        Path to the created YAML file.
    """
    if class_names is None:
        class_names = ["player", "goalkeeper", "referee", "ball"]
    
    dataset_config = {
        "path": str(Path(dataset_dir).absolute()),
        "train": train_path,
        "val": val_path,
        "names": {i: name for i, name in enumerate(class_names)}
    }
    
    if test_path:
        dataset_config["test"] = test_path
    
    # Write YAML
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        yaml.dump(dataset_config, f, default_flow_style=False, sort_keys=False)
    
    print(f"✓ Created dataset config: {output_path}")
    print(f"  Classes: {class_names}")
    
    return str(output_file)


def split_dataset(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.15,
    test_ratio: float = 0.05,
    seed: int = 42,
    copy_files: bool = True
) -> Dict[str, int]:
    """Split dataset into train/val/test sets.
    
    Args:
        images_dir: Directory containing images.
        labels_dir: Directory containing label files.
        output_dir: Output directory for split dataset.
        train_ratio: Fraction for training set.
        val_ratio: Fraction for validation set.
        test_ratio: Fraction for test set.
        seed: Random seed for reproducibility.
        copy_files: If True, copy files. If False, move files.
        
    Returns:
        Dictionary with counts for each split.
    """
    random.seed(seed)
    
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    output_path = Path(output_dir)
    
    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 0.001:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Get image files
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = [
        f for f in images_path.iterdir()
        if f.suffix.lower() in image_extensions
    ]
    
    # Shuffle files
    random.shuffle(image_files)
    
    # Calculate split sizes
    total = len(image_files)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    # Split files
    train_files = image_files[:train_size]
    val_files = image_files[train_size:train_size + val_size]
    test_files = image_files[train_size + val_size:]
    
    splits = {
        "train": train_files,
        "val": val_files,
        "test": test_files
    }
    
    counts = {}
    file_op = shutil.copy2 if copy_files else shutil.move
    
    for split_name, files in splits.items():
        if not files:
            counts[split_name] = 0
            continue
        
        # Create directories
        split_images_dir = output_path / split_name / "images"
        split_labels_dir = output_path / split_name / "labels"
        split_images_dir.mkdir(parents=True, exist_ok=True)
        split_labels_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy/move files
        for img_file in files:
            # Copy image
            file_op(img_file, split_images_dir / img_file.name)
            
            # Copy corresponding label if exists
            label_file = labels_path / (img_file.stem + ".txt")
            if label_file.exists():
                file_op(label_file, split_labels_dir / label_file.name)
        
        counts[split_name] = len(files)
    
    print(f"✓ Dataset split complete:")
    print(f"  Train: {counts['train']} images")
    print(f"  Val: {counts['val']} images")
    print(f"  Test: {counts['test']} images")
    
    return counts


def verify_dataset(
    dataset_dir: str,
    check_labels: bool = True,
    check_images: bool = True
) -> Dict[str, any]:
    """Verify dataset integrity.
    
    Args:
        dataset_dir: Root directory of the dataset.
        check_labels: Whether to check label files.
        check_images: Whether to validate image files.
        
    Returns:
        Dictionary with verification results.
    """
    import cv2
    
    dataset_path = Path(dataset_dir)
    results = {
        "total_images": 0,
        "total_labels": 0,
        "images_without_labels": [],
        "labels_without_images": [],
        "invalid_labels": [],
        "invalid_images": [],
        "class_counts": {}
    }
    
    # Check each split
    for split in ["train", "val", "test"]:
        images_dir = dataset_path / split / "images"
        labels_dir = dataset_path / split / "labels"
        
        if not images_dir.exists():
            continue
        
        # Get files
        image_files = set(f.stem for f in images_dir.iterdir() if f.is_file())
        label_files = set(f.stem for f in labels_dir.iterdir() if f.is_file()) \
                      if labels_dir.exists() else set()
        
        results["total_images"] += len(image_files)
        results["total_labels"] += len(label_files)
        
        # Check for mismatches
        images_without_labels = image_files - label_files
        labels_without_images = label_files - image_files
        
        results["images_without_labels"].extend(
            [f"{split}/{name}" for name in images_without_labels]
        )
        results["labels_without_images"].extend(
            [f"{split}/{name}" for name in labels_without_images]
        )
        
        # Check label format
        if check_labels and labels_dir.exists():
            for label_file in labels_dir.glob("*.txt"):
                try:
                    with open(label_file, "r") as f:
                        for line_num, line in enumerate(f, 1):
                            parts = line.strip().split()
                            if len(parts) == 0:
                                continue
                            if len(parts) != 5:
                                results["invalid_labels"].append(
                                    f"{label_file.name}:{line_num}"
                                )
                                continue
                            
                            class_id = int(parts[0])
                            results["class_counts"][class_id] = \
                                results["class_counts"].get(class_id, 0) + 1
                except Exception as e:
                    results["invalid_labels"].append(f"{label_file.name}: {e}")
        
        # Check image files
        if check_images:
            for img_file in images_dir.iterdir():
                if not img_file.is_file():
                    continue
                img = cv2.imread(str(img_file))
                if img is None:
                    results["invalid_images"].append(str(img_file))
    
    # Print summary
    print(f"Dataset Verification: {dataset_dir}")
    print(f"  Images: {results['total_images']}")
    print(f"  Labels: {results['total_labels']}")
    print(f"  Class distribution: {results['class_counts']}")
    
    if results["images_without_labels"]:
        print(f"  ⚠ Images without labels: {len(results['images_without_labels'])}")
    if results["labels_without_images"]:
        print(f"  ⚠ Labels without images: {len(results['labels_without_images'])}")
    if results["invalid_labels"]:
        print(f"  ✗ Invalid labels: {len(results['invalid_labels'])}")
    if results["invalid_images"]:
        print(f"  ✗ Invalid images: {len(results['invalid_images'])}")
    
    return results
