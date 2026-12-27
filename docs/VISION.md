# Vision (llm-vision)

## Overview

`llm-vision` provides a pure-Rust vision encoder foundation:

- Image container (`Image`, HWC f32)
- Resize (nearest-neighbor) and normalize (mean/std)
- Patch extraction (non-overlapping)
- Patch embedding (linear projection)
- Visual tokenization (`VisualTokens`) as a modality integration point

## Pipeline

1. Load/construct `Image` (e.g. from RGB u8 bytes)
2. Resize to encoder input size
3. Normalize per channel
4. Extract fixed-size patches
5. Embed each patch into `embed_dim` vector
6. Produce `VisualTokens` for multimodal fusion

## Modality Integration Point

`VisualTokens` contains a sequence of patch embeddings (`[num_patches][embed_dim]`) that can be prepended/concatenated with text token embeddings in a multimodal model.
