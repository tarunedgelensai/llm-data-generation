#!/usr/bin/env python3
"""
Filter and copy images based on quality scores from FridgeVision output.
Reads a JSON file from fridge_vision.py and copies images that meet quality criteria.
"""

import json
import shutil
import argparse
from pathlib import Path
from typing import List, Dict, Optional


def load_fridge_vision_results(json_path: Path) -> Dict:
    """Load and parse FridgeVision JSON output."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def filter_images_by_quality(
    results: Dict,
    min_score: int = 7,
    max_score: int = 10
) -> List[Dict]:
    """
    Filter images based on quality score.
    
    Args:
        results: FridgeVision results dictionary
        min_score: Minimum quality score (inclusive)
        max_score: Maximum quality score (inclusive)
    
    Returns:
        List of image analysis dictionaries that meet criteria
    """
    filtered = []
    
    for image_data in results.get('images', []):
        score = image_data.get('image_quality_score', 0)
        if min_score <= score <= max_score:
            filtered.append(image_data)
    
    return filtered


def find_image_file(
    image_ref: str,
    search_dirs: List[Path],
    extensions: List[str] = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
) -> Optional[Path]:
    """
    Find an image file in the search directories.
    
    Args:
        image_ref: Image filename from JSON
        search_dirs: Directories to search
        extensions: File extensions to try
    
    Returns:
        Path to image if found, None otherwise
    """
    # Try exact filename first
    for search_dir in search_dirs:
        for ext in [''] + extensions:
            # Try with and without extension
            if ext:
                image_path = search_dir / image_ref.replace(image_ref.split('.')[-1], ext.lstrip('.'))
            else:
                image_path = search_dir / image_ref
            
            if image_path.exists():
                return image_path
            
            # Try recursive search
            matches = list(search_dir.rglob(image_ref))
            if matches:
                return matches[0]
    
    return None


def find_label_file(
    image_path: Path,
    label_dirs: List[Path],
    label_extensions: List[str] = ['.txt', '.json', '.xml']
) -> Optional[Path]:
    """Find corresponding label file for an image."""
    image_stem = image_path.stem
    
    # Search in label directories
    for label_dir in label_dirs:
        for ext in label_extensions:
            label_path = label_dir / f"{image_stem}{ext}"
            if label_path.exists():
                return label_path
            
            # Try recursive search
            matches = list(label_dir.rglob(f"{image_stem}{ext}"))
            if matches:
                return matches[0]
    
    # Search in same directory as image
    for ext in label_extensions:
        label_path = image_path.parent / f"{image_stem}{ext}"
        if label_path.exists():
            return label_path
    
    return None


def copy_filtered_images(
    filtered_images: List[Dict],
    source_dirs: List[Path],
    dest_dir: Path,
    copy_labels: bool = True,
    label_dirs: Optional[List[Path]] = None,
    create_subdirs: bool = False
) -> tuple:
    """
    Copy filtered images to destination directory.
    
    Args:
        filtered_images: List of filtered image data from JSON
        source_dirs: Directories to search for images
        dest_dir: Destination directory
        copy_labels: Whether to copy label files
        label_dirs: Directories to search for labels
        create_subdirs: Create subdirectories for different quality scores
    
    Returns:
        Tuple of (images_copied, labels_copied, not_found)
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    if copy_labels:
        labels_dest = dest_dir / "labels"
        labels_dest.mkdir(exist_ok=True)
    
    images_copied = 0
    labels_copied = 0
    not_found = []
    
    for image_data in filtered_images:
        image_ref = image_data['image_ref']
        quality_score = image_data['image_quality_score']
        
        # Find source image
        image_path = find_image_file(image_ref, source_dirs)
        
        if not image_path:
            not_found.append(image_ref)
            print(f"⚠️  Image not found: {image_ref}")
            continue
        
        # Determine destination path
        if create_subdirs:
            score_dir = dest_dir / f"score_{quality_score}"
            score_dir.mkdir(exist_ok=True)
            dest_image_path = score_dir / image_path.name
        else:
            dest_image_path = dest_dir / image_path.name
        
        # Copy image
        try:
            shutil.copy2(image_path, dest_image_path)
            images_copied += 1
            print(f"✅ Copied: {image_ref} (score: {quality_score})")
        except Exception as e:
            print(f"❌ Error copying {image_ref}: {e}")
            continue
        
        # Copy label if requested
        if copy_labels and label_dirs:
            label_path = find_label_file(image_path, label_dirs)
            
            if label_path:
                if create_subdirs:
                    labels_score_dir = dest_dir / f"score_{quality_score}" / "labels"
                    labels_score_dir.mkdir(exist_ok=True)
                    dest_label_path = labels_score_dir / label_path.name
                else:
                    dest_label_path = labels_dest / label_path.name
                
                try:
                    shutil.copy2(label_path, dest_label_path)
                    labels_copied += 1
                except Exception as e:
                    print(f"⚠️  Error copying label for {image_ref}: {e}")
    
    return images_copied, labels_copied, not_found


def main():
    parser = argparse.ArgumentParser(
        description="Filter and copy images based on FridgeVision quality scores",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Copy images with quality score >= 7
  python filter_by_quality.py \\
    --json sample_100_output.json \\
    --source Sample_100 \\
    --dest high_quality_images \\
    --min-score 7

  # Copy only excellent images (score >= 9)
  python filter_by_quality.py \\
    --json output.json \\
    --source Filtered/images \\
    --dest excellent_images \\
    --min-score 9

  # Filter with YOLO-style dataset
  python filter_by_quality.py \\
    --json output.json \\
    --source Dataset_230925_Revised/valid/images \\
    --label-dir Dataset_230925_Revised/valid/labels \\
    --dest filtered_dataset \\
    --min-score 8

  # Create subdirectories for each score
  python filter_by_quality.py \\
    --json output.json \\
    --source Sample_100 \\
    --dest organized_by_score \\
    --min-score 7 \\
    --create-subdirs
        """
    )
    
    parser.add_argument(
        "--json",
        type=str,
        required=True,
        help="Path to FridgeVision JSON output file"
    )
    
    parser.add_argument(
        "--source",
        type=str,
        nargs="+",
        required=True,
        help="Source directory/directories to search for images"
    )
    
    parser.add_argument(
        "--dest",
        type=str,
        required=True,
        help="Destination directory for filtered images"
    )
    
    parser.add_argument(
        "--label-dir",
        type=str,
        nargs="+",
        default=None,
        help="Directory/directories to search for label files"
    )
    
    parser.add_argument(
        "--min-score",
        type=int,
        default=7,
        help="Minimum quality score (inclusive, default: 7)"
    )
    
    parser.add_argument(
        "--max-score",
        type=int,
        default=10,
        help="Maximum quality score (inclusive, default: 10)"
    )
    
    parser.add_argument(
        "--no-labels",
        action="store_true",
        help="Don't copy label files"
    )
    
    parser.add_argument(
        "--create-subdirs",
        action="store_true",
        help="Create subdirectories for each quality score (score_7, score_8, etc.)"
    )
    
    args = parser.parse_args()
    
    # Validate paths
    json_path = Path(args.json)
    if not json_path.exists():
        print(f"❌ Error: JSON file '{json_path}' not found")
        return 1
    
    source_dirs = [Path(s) for s in args.source]
    for source_dir in source_dirs:
        if not source_dir.exists():
            print(f"❌ Error: Source directory '{source_dir}' not found")
            return 1
    
    label_dirs = None
    if args.label_dir:
        label_dirs = [Path(ld) for ld in args.label_dir]
        for label_dir in label_dirs:
            if not label_dir.exists():
                print(f"❌ Error: Label directory '{label_dir}' not found")
                return 1
    
    dest_dir = Path(args.dest)
    
    # Load results
    print(f"📄 Loading results from: {json_path}")
    results = load_fridge_vision_results(json_path)
    
    total_images = len(results.get('images', []))
    print(f"📊 Total images in JSON: {total_images}")
    
    # Filter by quality
    print(f"🔍 Filtering images with score {args.min_score}-{args.max_score}...")
    filtered = filter_images_by_quality(results, args.min_score, args.max_score)
    
    print(f"✅ Found {len(filtered)} images meeting criteria ({len(filtered)/total_images*100:.1f}%)\n")
    
    if not filtered:
        print("⚠️  No images match the quality criteria")
        return 0
    
    # Copy filtered images
    print(f"📁 Copying to: {dest_dir}\n")
    images_copied, labels_copied, not_found = copy_filtered_images(
        filtered_images=filtered,
        source_dirs=source_dirs,
        dest_dir=dest_dir,
        copy_labels=not args.no_labels,
        label_dirs=label_dirs,
        create_subdirs=args.create_subdirs
    )
    
    # Summary
    print(f"\n{'='*60}")
    print(f"✅ Filtering complete!")
    print(f"   Images meeting criteria: {len(filtered)}")
    print(f"   Images copied: {images_copied}")
    if not args.no_labels:
        print(f"   Labels copied: {labels_copied}")
    if not_found:
        print(f"   Images not found: {len(not_found)}")
    print(f"   Destination: {dest_dir}")
    print(f"{'='*60}")
    
    if not_found:
        print(f"\n⚠️  {len(not_found)} images from JSON were not found in source directories:")
        for img in not_found[:10]:  # Show first 10
            print(f"     - {img}")
        if len(not_found) > 10:
            print(f"     ... and {len(not_found) - 10} more")
    
    return 0


if __name__ == "__main__":
    exit(main())

