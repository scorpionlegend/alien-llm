// llm-vision crate - Pure Rust image processing & visual encoding foundation
// Resize/normalize, patch extraction, patch embedding, visual tokenization, modality integration point.

#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<f32>, // HWC
}

impl Image {
    pub fn new(width: usize, height: usize, channels: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), width * height * channels, "image data size mismatch");
        assert!(channels > 0);
        Self { width, height, channels, data }
    }

    pub fn from_rgb_u8(width: usize, height: usize, pixels: &[u8]) -> Self {
        assert_eq!(pixels.len(), width * height * 3);
        let data = pixels.iter().map(|&p| p as f32 / 255.0).collect();
        Self { width, height, channels: 3, data }
    }

    pub fn get_pixel(&self, x: usize, y: usize) -> &[f32] {
        let idx = (y * self.width + x) * self.channels;
        &self.data[idx..idx + self.channels]
    }

    /// Nearest-neighbor resize.
    pub fn resize(&self, new_w: usize, new_h: usize) -> Self {
        assert!(new_w > 0 && new_h > 0);
        let mut out = vec![0.0f32; new_w * new_h * self.channels];
        for y in 0..new_h {
            let src_y = ((y * self.height) / new_h).min(self.height - 1);
            for x in 0..new_w {
                let src_x = ((x * self.width) / new_w).min(self.width - 1);
                let src = self.get_pixel(src_x, src_y);
                let dst_idx = (y * new_w + x) * self.channels;
                out[dst_idx..dst_idx + self.channels].copy_from_slice(src);
            }
        }
        Self { width: new_w, height: new_h, channels: self.channels, data: out }
    }

    /// Normalize channels: (x - mean[c]) / std[c]
    pub fn normalize(&self, mean: &[f32], std: &[f32]) -> Self {
        assert_eq!(mean.len(), self.channels);
        assert_eq!(std.len(), self.channels);
        let mut out = self.data.clone();
        for y in 0..self.height {
            for x in 0..self.width {
                let idx = (y * self.width + x) * self.channels;
                for c in 0..self.channels {
                    let s = if std[c].abs() < 1e-8 { 1.0 } else { std[c] };
                    out[idx + c] = (out[idx + c] - mean[c]) / s;
                }
            }
        }
        Self { width: self.width, height: self.height, channels: self.channels, data: out }
    }

    /// Scale to 0-1 is already represented; this clamps.
    pub fn clamp01(&self) -> Self {
        let mut out = self.data.clone();
        for v in &mut out { *v = v.clamp(0.0, 1.0); }
        Self { width: self.width, height: self.height, channels: self.channels, data: out }
    }
}

#[derive(Clone, Debug)]
pub struct Patch {
    pub y: usize,
    pub x: usize,
    pub data: Vec<f32>, // patch_h * patch_w * channels
}

/// Extract non-overlapping patches.
pub fn extract_patches(img: &Image, patch_h: usize, patch_w: usize) -> Vec<Patch> {
    assert!(patch_h > 0 && patch_w > 0);
    assert!(img.height % patch_h == 0 && img.width % patch_w == 0, "image size must be divisible by patch size");
    let mut patches = Vec::new();
    let rows = img.height / patch_h;
    let cols = img.width / patch_w;
    for py in 0..rows {
        for px in 0..cols {
            let mut data = Vec::with_capacity(patch_h * patch_w * img.channels);
            for y in 0..patch_h {
                for x in 0..patch_w {
                    let src_x = px * patch_w + x;
                    let src_y = py * patch_h + y;
                    data.extend_from_slice(img.get_pixel(src_x, src_y));
                }
            }
            patches.push(Patch { y: py, x: px, data });
        }
    }
    patches
}

#[derive(Clone, Debug)]
pub struct VisionEncoderConfig {
    pub image_width: usize,
    pub image_height: usize,
    pub patch_size: usize,
    pub channels: usize,
    pub embed_dim: usize,
}

impl VisionEncoderConfig {
    pub fn patch_dim(&self) -> usize { self.patch_size * self.patch_size * self.channels }
    pub fn num_patches(&self) -> usize { (self.image_width / self.patch_size) * (self.image_height / self.patch_size) }
}

#[derive(Clone, Debug)]
pub struct VisionEncoder {
    pub config: VisionEncoderConfig,
    pub proj_weight: Vec<f32>, // [embed_dim * patch_dim]
    pub proj_bias: Vec<f32>,   // [embed_dim]
}

impl VisionEncoder {
    pub fn new(config: VisionEncoderConfig) -> Self {
        let patch_dim = config.patch_dim();
        let mut proj_weight = vec![0.0f32; config.embed_dim * patch_dim];
        for i in 0..proj_weight.len() {
            proj_weight[i] = (((i * 7) % 13) as f32 - 6.0) * 0.01;
        }
        let proj_bias = vec![0.0f32; config.embed_dim];
        Self { config, proj_weight, proj_bias }
    }

    /// Linear patch embedding: embed_dim vector per patch.
    pub fn embed_patch(&self, patch: &Patch) -> Vec<f32> {
        let patch_dim = self.config.patch_dim();
        assert_eq!(patch.data.len(), patch_dim);
        let mut out = vec![0.0f32; self.config.embed_dim];
        for e in 0..self.config.embed_dim {
            let mut acc = self.proj_bias[e];
            let base = e * patch_dim;
            for i in 0..patch_dim {
                acc += self.proj_weight[base + i] * patch.data[i];
            }
            out[e] = acc;
        }
        out
    }
}

/// Visual tokens = sequence of patch embeddings (modality integration point).
#[derive(Clone, Debug)]
pub struct VisualTokens {
    pub tokens: Vec<Vec<f32>>, // [num_patches][embed_dim]
    pub embed_dim: usize,
    pub grid_h: usize,
    pub grid_w: usize,
}

impl VisualTokens {
    pub fn len(&self) -> usize { self.tokens.len() }
    pub fn is_empty(&self) -> bool { self.tokens.is_empty() }
    /// Flatten for integration with an LM embedding sequence.
    pub fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.tokens.len() * self.embed_dim);
        for t in &self.tokens { out.extend_from_slice(t); }
        out
    }
}

/// Full preprocessing + encoding pipeline.
pub fn encode_image(img: &Image, encoder: &VisionEncoder, mean: &[f32], std: &[f32]) -> VisualTokens {
    let cfg = &encoder.config;
    let resized = img.resize(cfg.image_width, cfg.image_height);
    let normalized = resized.normalize(mean, std);
    let patches = extract_patches(&normalized, cfg.patch_size, cfg.patch_size);
    let tokens: Vec<Vec<f32>> = patches.iter().map(|p| encoder.embed_patch(p)).collect();
    VisualTokens {
        tokens,
        embed_dim: cfg.embed_dim,
        grid_h: cfg.image_height / cfg.patch_size,
        grid_w: cfg.image_width / cfg.patch_size,
    }
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_and_normalize() {
        let img = Image::from_rgb_u8(2, 2, &[255,0,0, 0,255,0, 0,0,255, 255,255,255]);
        let resized = img.resize(4, 4);
        assert_eq!(resized.width, 4);
        assert_eq!(resized.height, 4);
        assert_eq!(resized.data.len(), 4*4*3);
        let norm = resized.normalize(&[0.5,0.5,0.5], &[0.5,0.5,0.5]);
        assert_eq!(norm.data.len(), 4*4*3);
        // red pixel (1,0,0) normalized => (1, -1, -1)
        assert!((norm.get_pixel(0,0)[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn patch_extraction_and_embedding() {
        let img = Image::new(4, 4, 3, vec![0.5; 4*4*3]);
        let patches = extract_patches(&img, 2, 2);
        assert_eq!(patches.len(), 4);
        assert_eq!(patches[0].data.len(), 2*2*3);
        let cfg = VisionEncoderConfig { image_width: 4, image_height: 4, patch_size: 2, channels: 3, embed_dim: 8 };
        let enc = VisionEncoder::new(cfg);
        let emb = enc.embed_patch(&patches[0]);
        assert_eq!(emb.len(), 8);
    }

    #[test]
    fn encode_image_pipeline() {
        let img = Image::from_rgb_u8(2, 2, &[10,20,30, 40,50,60, 70,80,90, 100,110,120]);
        let cfg = VisionEncoderConfig { image_width: 4, image_height: 4, patch_size: 2, channels: 3, embed_dim: 16 };
        let enc = VisionEncoder::new(cfg);
        let tokens = encode_image(&img, &enc, &[0.5,0.5,0.5], &[0.5,0.5,0.5]);
        assert_eq!(tokens.len(), 4);
        assert_eq!(tokens.embed_dim, 16);
        assert_eq!(tokens.flatten().len(), 4*16);
    }
}
