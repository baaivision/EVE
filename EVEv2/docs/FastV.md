# FastV Integration for EVEv2

FastV is a plug-and-play inference acceleration method that reduces computational costs by pruning redundant visual tokens during inference. This integration enables up to 45% FLOPs reduction without sacrificing performance.

## Overview

FastV works by:
1. Learning adaptive attention patterns in early layers
2. Ranking visual token importance based on hidden state norms
3. Pruning less important visual tokens after a specified layer
4. Maintaining only the most relevant visual information for the task

## Key Features

- **Plug-and-Play**: No retraining required, works with existing EVEv2 models
- **Configurable**: Control pruning layer and retention ratio
- **Efficient**: Reduces memory and computational costs significantly
- **Compatible**: Works with both Qwen2 and Llama3 base models

## Usage

### Command Line Interface

Enable FastV with the `--use-fastv` flag:

```bash
python -m eve.eval.run_eve \
    --model-path /path/to/eve-model \
    --model-type qwen2 \
    --image-file /path/to/image.jpg \
    --query "Describe this image" \
    --use-fastv \
    --fastv-prune-start-layer 2 \
    --fastv-prune-ratio 0.5
```

### Python API

```python
from eve.model.builder import load_pretrained_model
from eve.eval.run_eve import eval_model
import argparse

# Load model with FastV enabled
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path="/path/to/eve-model",
    model_type="qwen2",
    use_fastv=True,
    fastv_prune_start_layer=2,  # Start pruning after layer 2
    fastv_prune_ratio=0.5        # Keep 50% of visual tokens
)

# Model is ready for inference with FastV acceleration
```

### Configuration Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `use_fastv` | bool | False | Enable FastV token pruning |
| `fastv_prune_start_layer` | int | 2 | Layer index to start pruning (0-indexed) |
| `fastv_prune_ratio` | float | 0.5 | Ratio of visual tokens to KEEP (0.0-1.0) |

### Recommended Settings

Based on the FastV paper (ECCV 2024):

**Balanced Mode** (recommended):
```bash
--use-fastv --fastv-prune-start-layer 2 --fastv-prune-ratio 0.5
```
- Keeps 50% of visual tokens
- ~45% FLOPs reduction
- Minimal impact on accuracy

**Aggressive Mode**:
```bash
--use-fastv --fastv-prune-start-layer 2 --fastv-prune-ratio 0.25
```
- Keeps 25% of visual tokens
- ~60% FLOPs reduction
- May impact accuracy on complex visual reasoning tasks

**Conservative Mode**:
```bash
--use-fastv --fastv-prune-start-layer 3 --fastv-prune-ratio 0.75
```
- Keeps 75% of visual tokens
- ~20% FLOPs reduction
- Preserves most accuracy

## Performance Benchmarks

Expected performance improvements with FastV (based on original paper):

| Configuration | FLOPs Reduction | Latency Improvement | Accuracy Impact |
|--------------|----------------|---------------------|-----------------|
| K=2, R=50% | ~45% | ~40% faster | Minimal (<1%) |
| K=2, R=25% | ~60% | ~50% faster | Small (~2-3%) |
| K=3, R=75% | ~20% | ~15% faster | Negligible |

## How It Works

### Technical Details

1. **Token Embedding**: Visual patches are embedded into the language model space
2. **Early Processing**: First K layers process all visual tokens normally
3. **Importance Scoring**: After layer K, visual tokens are ranked by L2 norm of hidden states
4. **Pruning**: Only top R% of visual tokens are kept for remaining layers
5. **Text Preservation**: All text tokens are always preserved

### Algorithm Flow

```
Input Image → Vision Tokenizer → [576 visual tokens]
                                        ↓
Layer 0-1: Process all tokens (text + 576 visual)
                                        ↓
Layer 2: Apply FastV pruning (576 → 288 visual tokens)
                                        ↓
Layer 3-31: Process reduced tokens (text + 288 visual)
                                        ↓
Output: Generated text response
```

## Model Compatibility

FastV is compatible with:
- ✅ EVEv2 + Qwen2.5-7B-Instruct
- ✅ EVEv2 + Llama3-8B
- ✅ All EVEv2 model variants (anyratio, high-resolution)

**Note**: FastV is only applied during inference, not training.

## Example Scripts

### Basic Inference with FastV

```python
import torch
from PIL import Image
from eve.model.builder import load_pretrained_model
from eve.mm_utils import process_images, tokenizer_image_token
from eve.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from eve.conversation import conv_templates

# Load model with FastV
tokenizer, model, image_processor, _ = load_pretrained_model(
    model_path="your-model-path",
    model_type="qwen2",
    use_fastv=True,
    fastv_prune_start_layer=2,
    fastv_prune_ratio=0.5
)

# Load and process image
image = Image.open("example.jpg")
image_tensor = process_images([image], image_processor, None)[0]
image_tensor = image_tensor.unsqueeze(0).half().cuda()

# Prepare prompt
query = "What is in this image?"
prompt = DEFAULT_IMAGE_TOKEN + '\n' + query

conv = conv_templates["qwen_2"].copy()
conv.append_message(conv.roles[0], prompt)
conv.append_message(conv.roles[1], None)
prompt = conv.get_prompt()

# Tokenize
input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
input_ids = input_ids.unsqueeze(0).cuda()

# Generate with FastV acceleration
with torch.inference_mode():
    output_ids = model.generate(
        input_ids,
        images=image_tensor,
        max_new_tokens=512,
        use_cache=True
    )

# Decode output
output = tokenizer.batch_decode(output_ids[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
print(output)
```

### Batch Inference

FastV works seamlessly with batch inference:

```python
images = [Image.open(f"image_{i}.jpg") for i in range(4)]
image_tensors = process_images(images, image_processor, None)
image_tensors = torch.stack(image_tensors).half().cuda()

# FastV will prune tokens independently for each image in the batch
outputs = model.generate(input_ids, images=image_tensors, max_new_tokens=512)
```

## Troubleshooting

### Issue: No speedup observed

**Solution**: Ensure you're not running in training mode. FastV only activates during inference:
```python
model.eval()  # Set model to evaluation mode
with torch.inference_mode():
    # Run inference here
```

### Issue: Accuracy degradation

**Solution**: Try more conservative settings:
- Increase `fastv_prune_ratio` (e.g., 0.75 instead of 0.5)
- Increase `fastv_prune_start_layer` (e.g., 3 instead of 2)

### Issue: OOM errors with FastV

**Solution**: FastV should reduce memory usage. If you see OOM:
- Check that pruning is actually being applied (look for the print message)
- Verify batch size isn't too large

## Citation

If you use FastV in your research, please cite both EVE and FastV papers:

```bibtex
@inproceedings{fastv2024,
  title={An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models},
  booktitle={ECCV},
  year={2024}
}

@inproceedings{eve2024,
  title={EVE: Efficient Vision-Language Pre-training with Masked Prediction and Modality-Aware MoE},
  booktitle={NeurIPS},
  year={2024}
}
```

## References

- FastV Paper: https://arxiv.org/abs/2403.06764
- FastV GitHub: https://github.com/pkunlp-icler/FastV
- EVE Paper: [Your EVE paper link]
