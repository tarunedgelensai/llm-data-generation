# Azure OpenAI Setup Guide for Fridge Vision

This guide provides comprehensive instructions for setting up and using the Azure OpenAI version of the Fridge Vision analysis tool.

## 📋 Table of Contents

- [Prerequisites](#prerequisites)
- [Azure OpenAI Setup](#azure-openai-setup)
- [Environment Configuration](#environment-configuration)
- [Running the Script](#running-the-script)
- [Troubleshooting](#troubleshooting)
- [Model-Specific Notes](#model-specific-notes)
- [Best Practices](#best-practices)
- [FAQ](#faq)

## Prerequisites

### Required Azure Resources

1. **Azure Subscription**: Active Azure account
2. **Azure OpenAI Resource**: A deployed Azure OpenAI service
3. **Model Deployment**: At least one vision-capable model deployed

### Python Requirements

- Python 3.8 or higher
- Required packages:
  ```bash
  pip install openai pydantic
  ```

## Azure OpenAI Setup

### Step 1: Access Azure Portal

1. Navigate to [Azure Portal](https://portal.azure.com)
2. Search for "Azure OpenAI" in the top search bar
3. Select your Azure OpenAI resource (or create a new one)

### Step 2: Find Your Endpoint URL

1. In your Azure OpenAI resource, go to **"Keys and Endpoint"** (under Resource Management)
2. Copy the **Endpoint** URL
   - Format: `https://your-resource-name.cognitiveservices.azure.com/`
   - Example: `https://lvna-mhuz8peb-centralus.cognitiveservices.azure.com/`

### Step 3: Get Your API Key

From the same **"Keys and Endpoint"** page:
- Copy **KEY 1** or **KEY 2**
- Keep this secure - treat it like a password

### Step 4: Create a Deployment

This is the most important step - **you must create a deployment before using the script**.

1. In your Azure OpenAI resource, click **"Deployments"** or **"Model deployments"** (under Resource Management)
2. Click **"+ Create new deployment"** or **"Deploy model"**
3. Configure your deployment:
   - **Select a model**: Choose a vision-capable model:
     - ✅ **gpt-4o** (recommended - best for vision)
     - ✅ **gpt-4o-2024-11-20** (specific version)
     - ✅ **gpt-4-vision-preview** (older but stable)
     - ✅ **gpt-5-nano** (if available - reasoning model)
     - ❌ **gpt-35-turbo** (does NOT support vision)
   - **Deployment name**: Enter a memorable name
     - Example: `edgelensai-gpt-5-nano`
     - Example: `my-vision-deployment`
     - This name is what you'll use in the script
   - **Deployment type**: Standard
   - **Tokens per minute rate limit**: Set based on your needs
4. Click **"Create"** and wait 1-5 minutes for deployment to complete
5. Once status shows "Succeeded", note your **deployment name**

### Step 5: Verify Deployment

After creating the deployment:
1. Go to the **"Deployments"** page
2. Confirm your deployment is listed and status is "Succeeded"
3. Note the exact deployment name (case-sensitive!)

## Environment Configuration

### Required Environment Variables

Set these environment variables before running the script:

```bash
# Your Azure OpenAI API key
export AZURE_OPENAI_API_KEY="your-api-key-here"

# Your Azure OpenAI endpoint URL
export AZURE_OPENAI_ENDPOINT="https://your-resource.cognitiveservices.azure.com/"

# The name of your deployment
export AZURE_OPENAI_DEPLOYMENT_NAME="your-deployment-name"

# Optional: API version (defaults to 2025-01-01-preview)
export AZURE_OPENAI_API_VERSION="2025-01-01-preview"
```

### Example with Actual Values

```bash
export AZURE_OPENAI_API_KEY="your-actual-api-key-here"
export AZURE_OPENAI_ENDPOINT="https://your-resource-name.cognitiveservices.azure.com/"
export AZURE_OPENAI_DEPLOYMENT_NAME="your-deployment-name"
export AZURE_OPENAI_API_VERSION="2025-01-01-preview"
```

### Persistent Configuration

To avoid setting these every time, add them to your shell configuration:

**For bash (~/.bashrc or ~/.bash_profile):**
```bash
# Azure OpenAI Configuration
export AZURE_OPENAI_API_KEY="your-api-key"
export AZURE_OPENAI_ENDPOINT="https://your-resource.cognitiveservices.azure.com/"
export AZURE_OPENAI_DEPLOYMENT_NAME="your-deployment-name"
export AZURE_OPENAI_API_VERSION="2025-01-01-preview"
```

**For zsh (~/.zshrc):**
```bash
# Azure OpenAI Configuration
export AZURE_OPENAI_API_KEY="your-api-key"
export AZURE_OPENAI_ENDPOINT="https://your-resource.cognitiveservices.azure.com/"
export AZURE_OPENAI_DEPLOYMENT_NAME="your-deployment-name"
export AZURE_OPENAI_API_VERSION="2025-01-01-preview"
```

Then reload your shell:
```bash
source ~/.bashrc  # or ~/.zshrc
```

## Running the Script

### Basic Usage

```bash
python3 fridge_vision_azure.py --images-dir ./Sample_5 --output output.json
```

### Advanced Usage

```bash
# Custom batch size (smaller batches for large images)
python3 fridge_vision_azure.py \
  --images-dir ./images \
  --output analysis.json \
  --batch-size 2

# Quiet mode (suppress detailed batch output)
python3 fridge_vision_azure.py \
  --images-dir ./images \
  --output analysis.json \
  --quiet

# Override environment variables via command line
python3 fridge_vision_azure.py \
  --images-dir ./images \
  --output analysis.json \
  --api-key "your-api-key" \
  --endpoint "https://your-resource.cognitiveservices.azure.com/" \
  --deployment-name "your-deployment"
```

### Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--images-dir` | Directory containing fridge images | `images` |
| `--output` | Output JSON file path | `output_azure.json` |
| `--batch-size` | Number of images per batch | `8` |
| `--deployment-name` | Azure deployment name | From env var |
| `--api-key` | Azure API key | From env var |
| `--endpoint` | Azure endpoint URL | From env var |
| `--api-version` | Azure API version | `2025-01-01-preview` |
| `--quiet` | Suppress batch output | `False` |

## Troubleshooting

### Error: "AZURE_OPENAI_API_KEY not found"

**Cause**: Environment variable not set

**Solution**:
```bash
export AZURE_OPENAI_API_KEY="your-api-key"
```

Or pass it via command line:
```bash
python3 fridge_vision_azure.py --api-key "your-api-key" ...
```

---

### Error: "AZURE_OPENAI_ENDPOINT not found"

**Cause**: Environment variable not set

**Solution**:
```bash
export AZURE_OPENAI_ENDPOINT="https://your-resource.cognitiveservices.azure.com/"
```

Make sure to include the trailing slash!

---

### Error: "AZURE_OPENAI_DEPLOYMENT_NAME not found"

**Cause**: Environment variable not set

**Solution**:
```bash
export AZURE_OPENAI_DEPLOYMENT_NAME="your-deployment-name"
```

---

### Error: "DeploymentNotFound" or "404"

**Cause**: The deployment doesn't exist in your Azure OpenAI resource

**Solution**:
1. Go to Azure Portal → Your Azure OpenAI resource → Deployments
2. Check if the deployment exists
3. Verify the deployment name matches exactly (case-sensitive!)
4. If it doesn't exist, create it (see [Step 4: Create a Deployment](#step-4-create-a-deployment))

---

### Error: "401 - Access denied"

**Cause**: Invalid API key or wrong endpoint

**Solution**:
1. Verify your API key is correct
2. Check that you're using the correct Azure OpenAI resource
3. Ensure the key hasn't been regenerated in Azure Portal

---

### Error: "Unsupported parameter: 'temperature'"

**Cause**: Some reasoning models (like GPT-5-nano) don't support custom temperature

**Solution**: This is already handled in the latest version of the script. Update your script if you see this error.

---

### Error: "Unsupported parameter: 'max_tokens'"

**Cause**: Newer models require `max_completion_tokens` instead

**Solution**: This is already handled in the latest version of the script. Update your script if you see this error.

---

### Error: Model returns empty responses

**Cause**: Some reasoning models don't work with token limits

**Solution**: The script has been updated to work without token limits for compatibility. Make sure you're using the latest version.

---

### Script runs but no output file created

**Check**:
1. Look for error messages in the console
2. Verify the output directory exists and is writable
3. Check if the images directory contains valid image files

**Debug**:
```bash
# Run without --quiet to see detailed output
python3 fridge_vision_azure.py --images-dir ./images --output test.json
```

---

### Images not found in directory

**Solution**:
```bash
# Check what images exist
ls -lh ./Sample_5/*.jpg

# Verify the path
python3 fridge_vision_azure.py --images-dir ./Sample_5 --output test.json
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`

## Model-Specific Notes

### GPT-4o (Recommended)

- **Best for**: High-quality vision analysis
- **Supports**: Temperature control, max_tokens
- **Batch size**: 4-8 images per batch
- **Cost**: Higher token usage

```bash
# Example deployment name: gpt-4o, my-gpt4o-deployment
export AZURE_OPENAI_DEPLOYMENT_NAME="gpt-4o"
```

---

### GPT-5-nano (Reasoning Model)

- **Best for**: Complex reasoning tasks
- **Special notes**: 
  - Does NOT support custom temperature (always uses default)
  - Does NOT support max_completion_tokens
  - Includes reasoning tokens in usage
- **Batch size**: 2-4 images per batch (uses more tokens)
- **Cost**: Higher due to reasoning tokens

```bash
# Example deployment name
export AZURE_OPENAI_DEPLOYMENT_NAME="edgelensai-gpt-5-nano"
```

---

### GPT-4-Vision-Preview

- **Best for**: Stable, reliable vision analysis
- **Supports**: Most standard parameters
- **Batch size**: 4-8 images per batch
- **Cost**: Moderate

```bash
export AZURE_OPENAI_DEPLOYMENT_NAME="gpt-4-vision-preview"
```

## Best Practices

### 1. Batch Size Optimization

- **Large images**: Use smaller batch sizes (2-4)
- **Small images**: Use larger batch sizes (8-16)
- **Reasoning models**: Use smaller batches (2-4) due to higher token usage

### 2. Cost Management

- Start with a small test set to estimate costs
- Monitor usage in Azure Portal → Cost Management
- Use smaller batch sizes to control API calls
- Consider using `--quiet` mode to reduce console output overhead

### 3. Error Handling

- Always check the console output for errors
- Use smaller batches if you encounter timeout errors
- Verify your deployment is active before processing large datasets

### 4. Quality Control

- Review the output JSON to ensure quality
- Check `image_quality_score` field for filtering
- Use `filter_by_quality.py` to select high-quality images

### 5. Rate Limiting

- Set appropriate tokens-per-minute in Azure deployment settings
- Add delays between batches if hitting rate limits
- Monitor rate limit errors in Azure Portal

## FAQ

### Q: Do I need different API keys for different deployments?

**A**: No. One API key works for all deployments within the same Azure OpenAI resource.

---

### Q: Can I use multiple deployments with the same script?

**A**: Yes, just change the `AZURE_OPENAI_DEPLOYMENT_NAME` environment variable or use the `--deployment-name` argument.

---

### Q: What's the difference between OpenAI and Azure OpenAI?

**A**: 
- **OpenAI**: Direct API access, simpler setup, requires OpenAI account
- **Azure OpenAI**: Enterprise features, Azure integration, requires Azure subscription and deployment setup

---

### Q: How do I check my API usage and costs?

**A**: 
1. Azure Portal → Your OpenAI Resource → Metrics
2. Azure Portal → Cost Management → Cost Analysis
3. Filter by your OpenAI resource

---

### Q: Can I use the same deployment for both vision and text tasks?

**A**: Yes, vision-capable models (like GPT-4o) can handle both vision and text-only tasks.

---

### Q: What if my deployment gets deleted?

**A**: You'll need to create a new deployment with the same or different name, then update your `AZURE_OPENAI_DEPLOYMENT_NAME` variable.

---

### Q: Do reasoning tokens cost more?

**A**: Yes, some models (like GPT-5-nano) include reasoning tokens which are counted separately in usage but do contribute to costs.

---

### Q: Can I run this on multiple machines?

**A**: Yes, just set up the environment variables on each machine. All will use the same Azure deployment.

---

## Additional Resources

- [Azure OpenAI Documentation](https://learn.microsoft.com/en-us/azure/ai-services/openai/)
- [Azure OpenAI Pricing](https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/)
- [OpenAI Python SDK Documentation](https://github.com/openai/openai-python)
- [Main README](README.md) - General project documentation

---

## Support

For issues specific to Azure OpenAI setup:
1. Check the [Troubleshooting](#troubleshooting) section above
2. Review Azure OpenAI service health in Azure Portal
3. Open an issue on the GitHub repository with details about your error

For Azure OpenAI service issues:
- [Azure Support](https://azure.microsoft.com/en-us/support/)
- [Azure OpenAI Community](https://techcommunity.microsoft.com/t5/azure-ai-services/ct-p/Azure-AI-Services)

