// llm-multimodal crate - Pure Rust text+vision integration
// Joint embedding layer, multiple image handling, resolution/aspect ratio handling.

use llm_vision::{Image, VisionEncoder, VisualTokens, encode_image};

/// Resize preserving aspect ratio, then pad to target (letterbox).
pub fn letterbox_resize(img: &Image, target_w: usize, target_h: usize, pad_value: f32) -> Image {
    assert!(target_w > 0 && target_h > 0);
    let sw = img.width as f32;
    let sh = img.height as f32;
    let scale = (target_w as f32 / sw).min(target_h as f32 / sh);
    let new_w = ((sw * scale).round() as usize).max(1).min(target_w);
    let new_h = ((sh * scale).round() as usize).max(1).min(target_h);
    let resized = img.resize(new_w, new_h);

    let mut out = vec![pad_value; target_w * target_h * img.channels];
    let off_x = (target_w - new_w) / 2;
    let off_y = (target_h - new_h) / 2;
    for y in 0..new_h {
        for x in 0..new_w {
            let src = resized.get_pixel(x, y);
            let dst_idx = ((off_y + y) * target_w + (off_x + x)) * img.channels;
            out[dst_idx..dst_idx + img.channels].copy_from_slice(src);
        }
    }
    Image::new(target_w, target_h, img.channels, out)
}

#[derive(Clone, Debug)]
pub struct JointEmbeddingLayer {
    pub text_dim: usize,
    pub vision_dim: usize,
    pub joint_dim: usize,
    pub text_w: Vec<f32>,   // [joint_dim * text_dim]
    pub vision_w: Vec<f32>, // [joint_dim * vision_dim]
    pub text_b: Vec<f32>,
    pub vision_b: Vec<f32>,
}

impl JointEmbeddingLayer {
    pub fn new(text_dim: usize, vision_dim: usize, joint_dim: usize) -> Self {
        let mut text_w = vec![0.0f32; joint_dim * text_dim];
        let mut vision_w = vec![0.0f32; joint_dim * vision_dim];
        for i in 0..text_w.len() { text_w[i] = (((i * 5) % 11) as f32 - 5.0) * 0.01; }
        for i in 0..vision_w.len() { vision_w[i] = (((i * 7) % 13) as f32 - 6.0) * 0.01; }
        Self {
            text_dim, vision_dim, joint_dim,
            text_w,
            vision_w,
            text_b: vec![0.0; joint_dim],
            vision_b: vec![0.0; joint_dim],
        }
    }

    pub fn project_text(&self, emb: &[f32]) -> Vec<f32> {
        assert_eq!(emb.len(), self.text_dim);
        let mut out = self.text_b.clone();
        for j in 0..self.joint_dim {
            let base = j * self.text_dim;
            let mut acc = out[j];
            for i in 0..self.text_dim { acc += self.text_w[base + i] * emb[i]; }
            out[j] = acc;
        }
        out
    }

    pub fn project_vision(&self, emb: &[f32]) -> Vec<f32> {
        assert_eq!(emb.len(), self.vision_dim);
        let mut out = self.vision_b.clone();
        for j in 0..self.joint_dim {
            let base = j * self.vision_dim;
            let mut acc = out[j];
            for i in 0..self.vision_dim { acc += self.vision_w[base + i] * emb[i]; }
            out[j] = acc;
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct MultimodalSequence {
    pub embeddings: Vec<Vec<f32>>, // sequence in joint space
    pub joint_dim: usize,
    pub num_image_tokens: usize,
    pub num_text_tokens: usize,
    pub num_images: usize,
}

impl MultimodalSequence {
    pub fn len(&self) -> usize { self.embeddings.len() }
    pub fn is_empty(&self) -> bool { self.embeddings.is_empty() }
}

/// Encode multiple images with aspect-ratio handling and project to joint space.
pub fn encode_images(
    images: &[Image],
    encoder: &VisionEncoder,
    joint: &JointEmbeddingLayer,
    mean: &[f32],
    std: &[f32],
    pad_value: f32,
) -> Vec<Vec<f32>> {
    let mut all = Vec::new();
    for img in images {
        let prepared = letterbox_resize(img, encoder.config.image_width, encoder.config.image_height, pad_value);
        let vis: VisualTokens = encode_image(&prepared, encoder, mean, std);
        for tok in vis.tokens {
            all.push(joint.project_vision(&tok));
        }
    }
    all
}

/// Build a joint multimodal sequence: [image tokens...][text tokens...]
pub fn build_multimodal_sequence(
    images: &[Image],
    text_embeddings: &[Vec<f32>],
    encoder: &VisionEncoder,
    joint: &JointEmbeddingLayer,
    mean: &[f32],
    std: &[f32],
) -> MultimodalSequence {
    let image_tokens = encode_images(images, encoder, joint, mean, std, 0.0);
    let mut embeddings = Vec::new();
    let num_image_tokens = image_tokens.len();
    let num_images = images.len();
    embeddings.extend(image_tokens);
    let mut num_text_tokens = 0usize;
    for t in text_embeddings {
        embeddings.push(joint.project_text(t));
        num_text_tokens += 1;
    }
    MultimodalSequence { embeddings, joint_dim: joint.joint_dim, num_image_tokens, num_text_tokens, num_images }
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;
    use llm_vision::VisionEncoderConfig;

    #[test]
    fn letterbox_preserves_aspect() {
        let img = Image::new(8, 4, 3, vec![1.0; 8*4*3]); // wide
        let out = letterbox_resize(&img, 4, 4, 0.0);
        assert_eq!(out.width, 4);
        assert_eq!(out.height, 4);
        // top/bottom padding should exist (centered)
        assert_eq!(out.get_pixel(0,0)[0], 0.0); // padded
        assert_eq!(out.get_pixel(2,2)[0], 1.0); // content
    }

    #[test]
    fn multiple_images_and_text_integration() {
        let cfg = VisionEncoderConfig { image_width: 4, image_height: 4, patch_size: 2, channels: 3, embed_dim: 8 };
        let enc = VisionEncoder::new(cfg);
        let joint = JointEmbeddingLayer::new(8, 8, 16);
        let img1 = Image::new(2, 2, 3, vec![0.2; 2*2*3]);
        let img2 = Image::new(6, 3, 3, vec![0.8; 6*3*3]); // different aspect
        let text = vec![vec![0.1f32; 8], vec![0.2f32; 8]];
        let seq = build_multimodal_sequence(&[img1, img2], &text, &enc, &joint, &[0.5,0.5,0.5], &[0.5,0.5,0.5]);
        assert_eq!(seq.num_images, 2);
        assert_eq!(seq.num_text_tokens, 2);
        // 2 images * 4 patches each = 8 image tokens
        assert_eq!(seq.num_image_tokens, 8);
        assert_eq!(seq.len(), 10);
        assert!(seq.embeddings.iter().all(|e| e.len() == 16));
    }
}
