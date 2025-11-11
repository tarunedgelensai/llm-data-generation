#!/usr/bin/env python3
"""
Copy images and their corresponding label files from a source directory to a destination.
Supports YOLO-style datasets (images/ and labels/ folders) and other structures.
"""

import os
import shutil
import argparse
import random
from pathlib import Path
from typing import List, Tuple, Optional


def find_label_file(image_path: Path, label_dir: Optional[Path], label_extensions: Tuple[str, ...] = ('.txt', '.json', '.xml')) -> Optional[Path]:
    """
    Find the corresponding label file for an image.
    
    Args:
        image_path: Path to the image file
        label_dir: Directory containing labels (if None, searches in same dir as image)
        label_extensions: Extensions to try for label files
    
    Returns:
        Path to label file if found, None otherwise
    """
    image_stem = image_path.stem
    
    # If label_dir is specified, search there
    if label_dir:
        for ext in label_extensions:
            label_path = label_dir / f"{image_stem}{ext}"
            if label_path.exists():
                return label_path
    else:
        # Search in same directory as image
        image_dir = image_path.parent
        for ext in label_extensions:
            label_path = image_dir / f"{image_stem}{ext}"
            if label_path.exists():
                return label_path
    
    return None


def get_image_files(source_dir: Path, extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')) -> List[Path]:
    """Get all image files from source directory recursively."""
    image_files = []
    for ext in extensions:
        image_files.extend(source_dir.rglob(f"*{ext}"))
        image_files.extend(source_dir.rglob(f"*{ext.upper()}"))
    return sorted(image_files)


def copy_images_and_labels(
    source_dir: Path,
    dest_dir: Path,
    label_dir: Optional[Path] = None,
    preserve_structure: bool = True,
    copy_labels: bool = True,
    label_extensions: Tuple[str, ...] = ('.txt', '.json', '.xml'),
    image_extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.webp'),
    count: Optional[int] = None,
    seed: Optional[int] = None
) -> Tuple[int, int]:
    """
    Copy images and their corresponding label files.
    
    Args:
        source_dir: Source directory containing images
        dest_dir: Destination directory
        label_dir: Directory containing labels (if None, searches alongside images)
        preserve_structure: If True, preserve source directory structure; if False, flatten
        copy_labels: Whether to copy label files
        label_extensions: Extensions to look for label files
        image_extensions: Extensions for image files
        count: Number of images to randomly select (if None, copy all)
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (images_copied, labels_copied)
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    # Set random seed if provided
    if seed is not None:
        random.seed(seed)
        print(f"🎲 Random seed set to: {seed}")
    
    # Get all image files
    all_image_files = get_image_files(source_dir, image_extensions)
    
    if not all_image_files:
        print(f"⚠️  No images found in {source_dir}")
        return 0, 0
    
    # Randomly sample if count is specified
    if count is not None:
        if count > len(all_image_files):
            print(f"⚠️  Requested {count} images but only {len(all_image_files)} available. Copying all {len(all_image_files)} images.")
            image_files = all_image_files
        else:
            image_files = random.sample(all_image_files, count)
            print(f"🎲 Randomly selected {count} images from {len(all_image_files)} total")
    else:
        image_files = all_image_files
    
    images_copied = 0
    labels_copied = 0
    
    print(f"📁 Source: {source_dir}")
    print(f"📁 Destination: {dest_dir}")
    print(f"🖼️  Processing {len(image_files)} images\n")
    
    for image_path in image_files:
        try:
            # Determine destination path
            if preserve_structure:
                # Preserve relative path from source
                rel_path = image_path.relative_to(source_dir)
                dest_image_path = dest_dir / rel_path
            else:
                # Flatten: just use filename
                dest_image_path = dest_dir / image_path.name
            
            # Create destination directory if needed
            dest_image_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Copy image
            shutil.copy2(image_path, dest_image_path)
            images_copied += 1
            
            # Find and copy label file if requested
            if copy_labels:
                label_path = find_label_file(image_path, label_dir, label_extensions)
                
                if label_path:
                    if preserve_structure:
                        # Preserve structure for labels too
                        if label_dir:
                            # Calculate relative path from label_dir
                            rel_label_path = label_path.relative_to(label_dir)
                            dest_label_path = dest_dir / "labels" / rel_label_path
                        else:
                            # Label is in same dir as image
                            rel_path = label_path.relative_to(source_dir)
                            dest_label_path = dest_dir / rel_path
                    else:
                        # Flatten: use same name in labels subdirectory
                        dest_label_path = dest_dir / "labels" / label_path.name
                    
                    dest_label_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(label_path, dest_label_path)
                    labels_copied += 1
                else:
                    if copy_labels:
                        print(f"⚠️  No label found for {image_path.name}")
        
        except Exception as e:
            print(f"❌ Error copying {image_path}: {e}")
    
    return images_copied, labels_copied


def detect_yolo_structure(source_dir: Path) -> Optional[Tuple[Path, Path]]:
    """
    Detect if source directory has YOLO-style structure (images/ and labels/ folders).
    
    Returns:
        Tuple of (images_dir, labels_dir) if found, None otherwise
    """
    images_dir = source_dir / "images"
    labels_dir = source_dir / "labels"
    
    if images_dir.exists() and labels_dir.exists():
        return images_dir, labels_dir
    
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Copy images and their corresponding label files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Copy from YOLO-style dataset (auto-detects images/ and labels/ folders)
  python copy_images_labels.py --source Dataset_230925_Revised/valid --dest output_dataset

  # Randomly select and copy 100 images
  python copy_images_labels.py --source Dataset_230925_Revised/valid --dest output --count 100

  # Random selection with reproducible seed
  python copy_images_labels.py --source Dataset_230925_Revised/valid --dest output --count 50 --seed 42

  # Copy from flat directory structure
  python copy_images_labels.py --source images --dest output --label-dir labels

  # Copy only images (no labels)
  python copy_images_labels.py --source images --dest output --no-labels

  # Flatten structure (all files in one directory)
  python copy_images_labels.py --source Dataset_230925_Revised/valid --dest output --flatten
        """
    )
    
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Source directory containing images (and optionally labels)"
    )
    
    parser.add_argument(
        "--dest",
        type=str,
        required=True,
        help="Destination directory"
    )
    
    parser.add_argument(
        "--label-dir",
        type=str,
        default=None,
        help="Directory containing labels (if not specified, auto-detects YOLO structure or searches alongside images)"
    )
    
    parser.add_argument(
        "--flatten",
        action="store_true",
        help="Flatten directory structure (all files in destination root)"
    )
    
    parser.add_argument(
        "--no-labels",
        action="store_true",
        help="Don't copy label files, only images"
    )
    
    parser.add_argument(
        "--label-extensions",
        type=str,
        nargs="+",
        default=['.txt', '.json', '.xml'],
        help="Extensions for label files (default: .txt .json .xml)"
    )
    
    parser.add_argument(
        "--image-extensions",
        type=str,
        nargs="+",
        default=['.jpg', '.jpeg', '.png', '.bmp', '.webp'],
        help="Extensions for image files (default: .jpg .jpeg .png .bmp .webp)"
    )
    
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Number of images to randomly select and copy (if not specified, copies all)"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible random selection"
    )
    
    args = parser.parse_args()
    
    source_dir = Path(args.source)
    dest_dir = Path(args.dest)
    
    if not source_dir.exists():
        print(f"❌ Error: Source directory '{source_dir}' does not exist")
        return 1
    
    # Auto-detect YOLO structure if label_dir not specified
    label_dir = None
    if args.label_dir:
        label_dir = Path(args.label_dir)
        if not label_dir.exists():
            print(f"❌ Error: Label directory '{label_dir}' does not exist")
            return 1
    else:
        # Try to detect YOLO structure
        yolo_structure = detect_yolo_structure(source_dir)
        if yolo_structure:
            images_dir, labels_dir = yolo_structure
            print(f"✅ Detected YOLO structure:")
            print(f"   Images: {images_dir}")
            print(f"   Labels: {labels_dir}\n")
            source_dir = images_dir
            label_dir = labels_dir
    
    # Copy files
    images_copied, labels_copied = copy_images_and_labels(
        source_dir=source_dir,
        dest_dir=dest_dir,
        label_dir=label_dir,
        preserve_structure=not args.flatten,
        copy_labels=not args.no_labels,
        label_extensions=tuple(args.label_extensions),
        image_extensions=tuple(args.image_extensions),
        count=args.count,
        seed=args.seed
    )
    
    # Summary
    print(f"\n{'='*50}")
    print(f"✅ Copy complete!")
    print(f"   Images copied: {images_copied}")
    if not args.no_labels:
        print(f"   Labels copied: {labels_copied}")
    print(f"   Destination: {dest_dir}")
    print(f"{'='*50}")
    
    return 0


if __name__ == "__main__":
    exit(main())

