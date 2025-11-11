#!/usr/bin/env python3
"""
FridgeVision: Batch-analyze fridge images with structured outputs using OpenAI Vision API
Requires: OPENAI_API_KEY set in environment or via --api-key argument
"""

import os
import glob
import base64
import mimetypes
import textwrap
import json
import argparse
from typing import List
from pydantic import BaseModel, Field
from openai import OpenAI


# =========================
# Pydantic MODELS (simple types)
# =========================

class Placement(BaseModel):
    compartment: str = Field(
        description=(
            "Fridge zone. One of: 'main', 'freezer', 'door', "
            "'crisper_drawer', 'other', 'unknown'."
        )
    )
    shelf_level: str = Field(
        description=(
            "Vertical position within that compartment. One of: "
            "'top', 'upper_middle', 'lower_middle', 'bottom', "
            "'not_applicable', 'unknown'."
        )
    )
    horizontal_position: str = Field(
        description=(
            "Horizontal position in frame. One of: "
            "'left', 'center', 'right', 'unknown'."
        )
    )


class DetectedObject(BaseModel):
    object_id: int = Field(
        description="Sequential ID within this image, starting at 1."
    )
    label: str = Field(
        description=(
            "Short descriptive label grounded in pixels, e.g. "
            "'red apple', 'pack of apples', 'large watermelon', "
            "'milk carton', 'egg tray', 'rotting orange'."
        )
    )
    category: str = Field(
        description=(
            "Coarse category. Use closest of: "
            "fruit, vegetable, dairy, meat, fish, egg, beverage, sauce, "
            "condiment, leftover, packaged_food, bottle, jar, dessert, "
            "frozen_food, other, unknown."
        )
    )
    placement: Placement


class FridgeImageAnalysis(BaseModel):
    image_ref: str = Field(
        description="Exact IMAGE_REF for this image (we use the filename)."
    )
    fridge_type: str = Field(
        description=(
            "Overall fridge type. One of: "
            "single_compartment, top_freezer, bottom_freezer, side_by_side, "
            "french_door, mini_compact, showcase_glass_door, unknown."
        )
    )
    fridge_description: str = Field(
        description=(
            "1–2 concise sentences describing internal layout: "
            "shelves, drawers, door racks, visible freezer, etc. "
            "No opinions or cleanliness judgments."
        )
    )
    objects: List[DetectedObject] = Field(
        description=(
            "List all clearly visible relevant items. Use conservative, "
            "pixel-grounded descriptions. If ambiguous: generic labels like "
            "'unidentified bottle' with suitable category."
        )
    )
    image_quality_score: int = Field(
        description=(
            "Image quality from 1–10. "
            "9–10 excellent; 7–8 good; 5–6 usable; 3–4 poor; 1–2 nearly unusable."
        )
    )
    image_quality_description: str = Field(
        description=(
            "10–15 word technical description of quality only: "
            "lighting, blur, noise, reflections, cropping. "
            "No comments on freshness/safety."
        )
    )


class FridgeBatchAnalysis(BaseModel):
    images: List[FridgeImageAnalysis]


# =========================
# SYSTEM PROMPT
# =========================

SYSTEM_PROMPT = textwrap.dedent("""
You are FridgeVision, a production-grade vision assistant that analyzes images from
cameras placed inside or facing open refrigerators.

GLOBAL RULES
- You MUST output a single JSON object that matches the FridgeBatchAnalysis schema:
  {
    "images": [ {FridgeImageAnalysis}, ... ]
  }
- For each IMAGE_REF block in the input:
    - Look ONLY at that associated image.
    - Create exactly one FridgeImageAnalysis object.
    - Set image_ref EXACTLY to that IMAGE_REF (case-sensitive).
- Output JSON ONLY. No markdown, no explanations, no extra keys.
- If uncertain, choose the closest allowed value or 'unknown' / 'not_applicable'.
- Do NOT invent new enum values or additional fields.

1. FRIDGE TYPE (fridge_type)
- Choose from:
  single_compartment, top_freezer, bottom_freezer, side_by_side,
  french_door, mini_compact, showcase_glass_door, unknown.
- Infer from visible structure (shelves, freezer location, doors, drawers).
- If only interior is visible and ambiguous, pick the most plausible or 'unknown'.

2. FRIDGE DESCRIPTION (fridge_description)
- 1–2 factual sentences:
  - Mention shelf count/arrangement, door racks, drawers, freezer trays if visible.
  - Optionally describe high-level organization (e.g. bottles on door, produce in drawer).
- No judgments on hygiene, healthiness, or user behavior.

3. OBJECTS (objects)
- Include each clearly visible relevant item:
  - Singles: 'red apple', 'milk carton', 'tomato'.
  - Groups: 'pack of apples', 'egg tray', '6-pack soda cans'.
  - Large: 'large watermelon slice', 'pizza box', 'yogurt multipack'.
  - Degraded ONLY if visually obvious: 'rotting orange', 'wilted lettuce'.
- label:
  - Short, specific, pixel-grounded. No hallucinated brands.
  - If ambiguous: 'green leafy vegetable', 'dark beverage bottle',
    'plastic container with leftovers', etc.
- category:
  - Use the closest of:
    fruit, vegetable, dairy, meat, fish, egg, beverage, sauce, condiment,
    leftover, packaged_food, bottle, jar, dessert, frozen_food, other, unknown.
- Avoid over-counting identical clusters; you may group them.

4. PLACEMENT (placement)
For each object, estimate:
- compartment:
  - main, freezer, door, crisper_drawer, other, unknown.
- shelf_level:
  - top, upper_middle, lower_middle, bottom
  - not_applicable for door shelves, drawers, or single-surface close-ups.
  - unknown if perspective too ambiguous.
- horizontal_position:
  - left, center, right relative to visible frame.
  - unknown if unclear.
Choose conservative values; if unsure, use 'unknown' or 'not_applicable'
instead of over-precise guesses.

5. IMAGE QUALITY
- image_quality_score (1–10):
  - Consider lighting, exposure, focus, blur, motion, occlusion, noise, framing.
- image_quality_description:
  - 10–15 words.
  - ONLY technical aspects, e.g.:
    'Even lighting, sharp focus, minimal noise, labels clearly readable.'
    'Dim lighting, blur and noise, strong reflections, difficult to see contents.'
  - No comments on freshness, smell, safety, or cleanliness.

VALIDATION
- Final response must be valid JSON for FridgeBatchAnalysis:
  {
    "images": [
      {
        "image_ref": "...",
        "fridge_type": "...",
        "fridge_description": "...",
        "objects": [ ... ],
        "image_quality_score": N,
        "image_quality_description": "..."
      },
      ...
    ]
  }
- No trailing commas, no markdown fences, no extra wrapper fields.
""").strip()


# =========================
# HELPER FUNCTIONS
# =========================

def get_image_paths(images_dir: str) -> List[str]:
    """Find all image files in the specified directory."""
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    paths = [
        p for p in glob.glob(os.path.join(images_dir, "*"))
        if p.lower().endswith(exts)
    ]
    return sorted(paths)


def image_to_data_url(path: str) -> str:
    """Convert an image file to a base64 data URL."""
    mime, _ = mimetypes.guess_type(path)
    if mime is None:
        mime = "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def chunk(lst: List, size: int):
    """Split a list into chunks of specified size."""
    for i in range(0, len(lst), size):
        yield lst[i:i+size]


def build_messages_for_batch(image_paths: List[str]) -> List[dict]:
    """Build API messages for a batch of images."""
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "input_text",
                    "text": SYSTEM_PROMPT
                }
            ],
        }
    ]
    for path in image_paths:
        image_ref = os.path.basename(path)
        data_url = image_to_data_url(path)
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"IMAGE_REF: {image_ref}"
                    },
                    {
                        "type": "input_image",
                        "image_url": data_url
                    },
                ],
            }
        )
    return messages


def call_batch_with_structured_output(messages: List[dict], model_name: str, client: OpenAI, quiet: bool = False) -> FridgeBatchAnalysis:
    """
    Call OpenAI Responses API with structured output.
    Uses responses.parse + output_parsed for guaranteed schema compliance.
    """
    response = client.responses.parse(
        model=model_name,
        input=messages,
        max_output_tokens=4096,
        text_format=FridgeBatchAnalysis,
    )
    parsed: FridgeBatchAnalysis = response.output_parsed

    # Debug / validation print for this batch (unless quiet mode)
    if not quiet:
        print("=== Batch parsed JSON ===")
        print(parsed.model_dump_json(indent=2))

    return parsed


# =========================
# ARGUMENT PARSER
# =========================

def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="FridgeVision: Batch-analyze fridge images with structured outputs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default settings (images in ./images, output to output.json)
  python fridge_vision.py

  # Specify custom paths
  python fridge_vision.py --images-dir /path/to/images --output /path/to/results.json

  # Use different model and batch size
  python fridge_vision.py --model gpt-4.1-nano --batch-size 4

  # Use API key from command line (not recommended for security)
  python fridge_vision.py --api-key sk-...
        """
    )
    
    parser.add_argument(
        "--images-dir",
        type=str,
        default="images",
        help="Directory containing fridge images (default: 'images')"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="output.json",
        help="Output JSON file path (default: 'output.json')"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of images to process per batch (default: 8)"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4.1",
        help="OpenAI model to use (default: 'gpt-4.1'). Options: gpt-4.1, gpt-4.1-nano, gpt-5, etc."
    )
    
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenAI API key (optional, prefers OPENAI_API_KEY environment variable)"
    )
    
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress batch JSON output (only show summary)"
    )
    
    return parser.parse_args()


# =========================
# MAIN EXECUTION
# =========================

def main():
    """Main function to process all fridge images."""
    args = parse_arguments()
    
    # Set up API key
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "Error: OPENAI_API_KEY not found.\n"
            "Please set it as an environment variable or use --api-key argument."
        )
    
    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)
    
    # Validate images directory exists
    if not os.path.isdir(args.images_dir):
        raise SystemExit(f"Error: Images directory '{args.images_dir}' does not exist.")
    
    # Find all images
    image_paths = get_image_paths(args.images_dir)
    if not image_paths:
        raise SystemExit(
            f"Error: No images found in '{args.images_dir}'.\n"
            f"Supported formats: .jpg, .jpeg, .png, .webp, .bmp"
        )

    print(f"📁 Images directory: {args.images_dir}")
    print(f"📄 Output file: {args.output}")
    print(f"🤖 Model: {args.model}")
    print(f"📦 Batch size: {args.batch_size}")
    print(f"🖼️  Found {len(image_paths)} images.")
    print(f"Processing in batches of up to {args.batch_size}...\n")

    # Process images in batches
    all_results: List[FridgeImageAnalysis] = []

    for batch_idx, batch_paths in enumerate(chunk(image_paths, args.batch_size), start=1):
        print(f"--- Calling batch {batch_idx} with {len(batch_paths)} images ---")
        messages = build_messages_for_batch(batch_paths)
        batch_result = call_batch_with_structured_output(messages, args.model, client, args.quiet)
        all_results.extend(batch_result.images)
        print()

    # Combine all results into one JSON file
    combined = FridgeBatchAnalysis(images=all_results)
    
    if not args.quiet:
        print("\n=== COMBINED JSON RESULT (ALL BATCHES) ===")
        final_json = combined.model_dump_json(indent=2)
        print(final_json)
        print()
    else:
        final_json = combined.model_dump_json(indent=2)

    # Save to file
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    with open(args.output, "w") as f:
        f.write(final_json)
    
    print(f"✅ Results saved to {args.output}")
    print(f"📊 Total images analyzed: {len(all_results)}")


if __name__ == "__main__":
    main()

