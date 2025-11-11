# LLM Dataset Generation for Fridge Vision

A comprehensive toolkit for generating structured datasets from fridge images using Large Language Models (LLMs) with vision capabilities. This project provides tools to analyze fridge images, extract structured information, and filter high-quality images for training computer vision models.

## 🎯 Features

- **Vision-based Analysis**: Analyze fridge images using OpenAI GPT-4 Vision or Azure OpenAI Vision models
- **Structured Output**: Generate JSON datasets with detailed object detection, placement, and quality metrics
- **Batch Processing**: Process multiple images efficiently in configurable batches
- **Quality Filtering**: Filter images based on quality scores for dataset curation
- **Image Management**: Copy and organize images with their corresponding labels
- **Multi-Provider Support**: Works with both OpenAI and Azure OpenAI APIs

## 📋 Requirements

- Python 3.8+
- OpenAI Python SDK (`openai`)
- Pydantic (`pydantic`)

## 🚀 Installation

1. Clone the repository:
```bash
git clone https://github.com/tarunedgelensai/llm-data-generation.git
cd llm-data-generation
```

2. Install dependencies:
```bash
pip install openai pydantic
```

## 🔧 Configuration

### OpenAI API Setup

For using `fridge_vision.py`:

```bash
export OPENAI_API_KEY="your-openai-api-key-here"
```

### Azure OpenAI Setup

For using `fridge_vision_azure.py`:

```bash
export AZURE_OPENAI_API_KEY="your-azure-openai-api-key"
export AZURE_OPENAI_ENDPOINT="https://your-resource.cognitiveservices.azure.com/"
export AZURE_OPENAI_DEPLOYMENT_NAME="your-deployment-name"
export AZURE_OPENAI_API_VERSION="2025-01-01-preview"  # Optional, defaults to 2025-01-01-preview
```

> 📘 **For detailed Azure OpenAI setup instructions, troubleshooting, and best practices, see [README_AZURE.md](README_AZURE.md)**

## 📖 Usage

### 1. Fridge Vision Analysis (OpenAI)

Analyze fridge images using OpenAI's Vision API:

```bash
# Basic usage (uses ./images directory, outputs to output.json)
python fridge_vision.py

# Custom paths
python fridge_vision.py --images-dir /path/to/images --output /path/to/results.json

# Custom model and batch size
python fridge_vision.py --model gpt-4.1 --batch-size 4

# Quiet mode (suppress batch output)
python fridge_vision.py --quiet
```

**Arguments:**
- `--images-dir`: Directory containing fridge images (default: `images`)
- `--output`: Output JSON file path (default: `output.json`)
- `--batch-size`: Number of images per batch (default: `8`)
- `--model`: OpenAI model to use (default: `gpt-4.1`)
- `--api-key`: OpenAI API key (optional, prefers env var)
- `--quiet`: Suppress batch JSON output

### 2. Fridge Vision Analysis (Azure OpenAI)

Analyze fridge images using Azure OpenAI:

```bash
# Basic usage
python fridge_vision_azure.py

# Custom configuration
python fridge_vision_azure.py \
  --images-dir ./images \
  --output output_azure.json \
  --deployment-name gpt-4-vision \
  --batch-size 4
```

**Arguments:**
- `--images-dir`: Directory containing fridge images (default: `images`)
- `--output`: Output JSON file path (default: `output_azure.json`)
- `--batch-size`: Number of images per batch (default: `8`)
- `--deployment-name`: Azure OpenAI deployment name
- `--api-key`: Azure OpenAI API key (optional, prefers env var)
- `--endpoint`: Azure OpenAI endpoint URL (optional, prefers env var)
- `--api-version`: Azure OpenAI API version (optional)
- `--quiet`: Suppress batch JSON output

### 3. Filter Images by Quality

Filter images based on quality scores from FridgeVision output:

```bash
# Filter high-quality images (score 7-10)
python filter_by_quality.py \
  --json output.json \
  --source ./images \
  --dest ./high_quality_images \
  --min-score 7 \
  --max-score 10

# Filter only excellent images (score 9-10)
python filter_by_quality.py \
  --json output.json \
  --source ./images \
  --dest ./excellent_images \
  --min-score 9

# Filter with YOLO-style dataset structure
python filter_by_quality.py \
  --json output.json \
  --source Dataset_230925_Revised/valid/images \
  --label-dir Dataset_230925_Revised/valid/labels \
  --dest filtered_dataset \
  --min-score 8

# Create subdirectories organized by score
python filter_by_quality.py \
  --json output.json \
  --source ./images \
  --dest organized_by_score \
  --min-score 7 \
  --create-subdirs
```

**Arguments:**
- `--json`: Path to FridgeVision JSON output file (required)
- `--source`: Source directory/directories to search for images (required, can specify multiple)
- `--dest`: Destination directory for filtered images (required)
- `--min-score`: Minimum quality score (default: `7`)
- `--max-score`: Maximum quality score (default: `10`)
- `--label-dir`: Directory/directories to search for label files (optional, can specify multiple)
- `--no-labels`: Don't copy label files, only images
- `--create-subdirs`: Create subdirectories for each quality score (score_7, score_8, etc.)

### 4. Copy Images and Labels

Copy images and their corresponding label files:

```bash
# Copy from YOLO-style dataset (auto-detects images/ and labels/ folders)
python copy_images_labels.py \
  --source Dataset_230925_Revised/valid \
  --dest output_dataset

# Randomly select and copy 100 images
python copy_images_labels.py \
  --source Dataset_230925_Revised/train \
  --dest ./Sample_100 \
  --count 100

# Random selection with reproducible seed
python copy_images_labels.py \
  --source Dataset_230925_Revised/train \
  --dest ./Sample_100 \
  --count 100 \
  --seed 42

# Copy from flat directory structure
python copy_images_labels.py \
  --source ./images \
  --dest ./Filtered \
  --label-dir ./labels

# Copy only images (no labels)
python copy_images_labels.py \
  --source ./images \
  --dest ./output \
  --no-labels

# Flatten structure (all files in one directory)
python copy_images_labels.py \
  --source Dataset_230925_Revised/valid \
  --dest ./output \
  --flatten
```

**Arguments:**
- `--source`: Source directory containing images (required)
- `--dest`: Destination directory (required)
- `--count`: Number of images to randomly select and copy (optional, if not specified copies all)
- `--seed`: Random seed for reproducible random selection (optional)
- `--label-dir`: Custom label directory path (optional, auto-detects YOLO structure if not specified)
- `--flatten`: Flatten directory structure (all files in destination root)
- `--no-labels`: Don't copy label files, only images
- `--label-extensions`: Extensions for label files (default: `.txt .json .xml`)
- `--image-extensions`: Extensions for image files (default: `.jpg .jpeg .png .bmp .webp`)

## 📊 Output Format

The FridgeVision scripts generate JSON files with the following structure:

```json
{
  "images": [
    {
      "image_ref": "filename.jpg",
      "fridge_type": "top_freezer",
      "fridge_description": "Standard refrigerator with three shelves and a bottom crisper drawer.",
      "objects": [
        {
          "object_id": 1,
          "label": "red apple",
          "category": "fruit",
          "placement": {
            "compartment": "main",
            "shelf_level": "upper_middle",
            "horizontal_position": "center"
          }
        }
      ],
      "image_quality_score": 8,
      "image_quality_description": "Well-lit, sharp focus, minimal noise, contents clearly visible."
    }
  ]
}
```

## 📁 Project Structure

```
LLM_Dataset_Generation/
├── fridge_vision.py              # OpenAI-based fridge image analysis
├── fridge_vision_azure.py        # Azure OpenAI-based fridge image analysis
├── filter_by_quality.py         # Filter images by quality scores
├── copy_images_labels.py         # Copy images and labels
├── Fridge_dataset.ipynb         # Jupyter notebook for interactive analysis
├── output.json                   # Sample output from OpenAI analysis
├── sample_100_output.json       # Sample output from 100 images
├── sample_5_azure_output.json   # Sample Azure OpenAI output
├── .gitignore                    # Git ignore rules
├── README.md                     # Main documentation
└── README_AZURE.md               # Azure OpenAI specific documentation
```

## 🔍 Data Models

The project uses Pydantic models for structured output:

- **Placement**: Compartment, shelf level, and horizontal position
- **DetectedObject**: Object ID, label, category, and placement
- **FridgeImageAnalysis**: Complete analysis for a single image
- **FridgeBatchAnalysis**: Collection of image analyses

## 📝 Examples

### Example 1: Complete Workflow

```bash
# 1. Analyze images with OpenAI
python fridge_vision.py --images-dir ./images --output analysis.json

# 2. Filter high-quality images
python filter_by_quality.py \
  --json analysis.json \
  --source ./images \
  --dest ./high_quality \
  --min-score 8

# 3. Copy filtered images to new location
python copy_images_labels.py \
  --source ./high_quality \
  --dest ./dataset/train
```

### Example 2: Using Azure OpenAI

```bash
# Set Azure credentials
export AZURE_OPENAI_API_KEY="your-key"
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
export AZURE_OPENAI_DEPLOYMENT_NAME="gpt-4-vision"

# Run analysis
python fridge_vision_azure.py \
  --images-dir ./images \
  --output azure_analysis.json \
  --batch-size 4
```

## 🛠️ Development

### Running Tests

Currently, the project focuses on practical usage. For development:

1. Ensure all dependencies are installed
2. Test with a small image set first
3. Monitor API usage and costs

### Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## ⚠️ Important Notes

- **API Costs**: Vision API calls can be expensive. Monitor your usage.
- **Rate Limits**: Be aware of API rate limits when processing large batches.
- **Image Formats**: Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`
- **Dataset Folders**: Large dataset folders are excluded from git (see `.gitignore`)
- **Azure OpenAI**: 
  - Requires creating a deployment in Azure Portal before use
  - Ensure your deployment supports vision capabilities (GPT-4 Vision, GPT-4o, or similar)
  - Different models may have different parameter requirements
  - See [README_AZURE.md](README_AZURE.md) for detailed Azure setup and troubleshooting
- **Structured Output**: Both scripts use JSON mode to ensure structured, parseable output

## 📄 License

This project is provided as-is for research and development purposes.

## 🤝 Support

For issues, questions, or contributions, please open an issue on the GitHub repository.

## 🙏 Acknowledgments

- OpenAI for the Vision API
- Azure OpenAI for alternative API access
- Pydantic for structured data validation

