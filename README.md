# NeuroLIP: Interpretable and Fair Cross-Modal Alignment of fMRI and Phenotypic Text

> **Note:** The model architecture is available in this repository. The full training code will be released upon acceptance of the paper.

## Repository Structure

```text
src/
└── transformers/
    └── models/
        ├── bnt/
        │   ├── configuration_bnt.py          # BNTConfig (extends ViTConfig with num_clusters)
        │   └── modeling_bnt.py               # DEC, BNTModel, BNTForImageClassification
        ├── vit/
        │   └── modeling_vit.py               # ViT backbone
        └── vision_text_dual_encoder/
            └── modeling_vision_text_dual_encoder.py  # VisionTextDualEncoderModel + PureAttentionPoolingBlock
```
