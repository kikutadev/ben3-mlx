---
license: other
license_name: ben3-mit-and-dinov3
license_link: https://huggingface.co/kikuta/BEN3-MLX/blob/main/DINOV3_LICENSE.md
library_name: mlx
pipeline_tag: image-segmentation
base_model: PramaLLC/BEN3
tags:
- mlx
- apple-silicon
- background-removal
- ben3
- image-matting
---

# BEN3 MLX

Native MLX conversion of the official BEN3 model for Apple Silicon, available in FP32 and FP16. No PyTorch or Transformers required at inference time.

| File | Precision | Bytes |
|---|---|---:|
| model.fp32.safetensors | FP32 | 464464010 |
| model.fp16.safetensors | FP16 | 232251422 |

## Usage

Install the MIT implementation from [GitHub](https://github.com/kikutadev/ben3-mlx):

```sh
pip install git+https://github.com/kikutadev/ben3-mlx.git
```

Then run:

```python
from ben3_mlx import BEN3
from PIL import Image
model = BEN3.from_pretrained("kikuta/BEN3-MLX", precision="fp16")
model.inference(Image.open("input.png")).save("foreground.png")
```

Default model input is 1024 × 1024; alpha is resized to original dimensions. No training or fine-tuning was performed. Exported files were loaded strictly and round-tripped with exact tensor equality; tested alpha outputs also matched the original-layout MLX checkpoint exactly. Only the public generator is included, not the proprietary MHFNet fusion network. Results may differ from the commercial service on fine or translucent edges.

## Provenance and terms

- [BEN3 upstream implementation](https://github.com/PramaLLC/BEN3), commit 852e1a702beec9ab1d2fed2f09c9e36899f14c4e
- [Official weights](https://huggingface.co/PramaLLC/BEN3), revision 7b3e49e2b12e5ea3fc18ca52a410dc9fe3e9f538
- [StudioYebisu safetensors conversion](https://huggingface.co/StudioYebisu-ship-it/BEN3-safetensors-ComfyUI), revision daa332318560b94800483f8670cbaf0c5dd1c4e9
- [DINOv3](https://github.com/facebookresearch/dinov3), Meta AI
- [S3OD](https://github.com/KupynOrest/s3od), [DPT](https://github.com/isl-org/DPT)

The BEN3 generator is released under MIT subject to applicable third-party terms. These weights include DINOv3-derived parameters and redistribution is subject to the DINOv3 License; see the accompanying full `DINOV3_LICENSE.md` and `LICENSE`. The weights are **not solely MIT licensed**. The port source is separately MIT licensed.
