# Multimodal Integration (llm-multimodal)

## Overview

`llm-multimodal` provides pure-Rust integration between text and vision embeddings.

## Features

- **Aspect-ratio handling:** `letterbox_resize` resizes images to the encoder input size while preserving aspect ratio and padding.
- **Joint embedding layer:** `JointEmbeddingLayer` projects text and vision embeddings into a shared joint space.
- **Multiple image handling:** `encode_images` encodes and projects multiple images into a single token sequence.
- **Sequence builder:** `build_multimodal_sequence` produces a joint sequence `[image tokens...][text tokens...]`.

## API

- `letterbox_resize(img, target_w, target_h, pad_value) -> Image`
- `JointEmbeddingLayer::new(text_dim, vision_dim, joint_dim)`
- `encode_images(images, encoder, joint, mean, std, pad_value) -> Vec<Vec<f32>>`
- `build_multimodal_sequence(images, text_embeddings, encoder, joint, mean, std) -> MultimodalSequence`

## Notes

- Visual tokens come from `llm-vision` patch embeddings.
- The joint sequence is the integration point for multimodal Transformer inputs.
- Current implementation is a pure-Rust foundation; end-to-end multimodal training/generation is wired through later model/runtime milestones.
