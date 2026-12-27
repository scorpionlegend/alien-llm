// llm-dataset crate - Pure Rust dataset pipeline
// File/stream loading, batching, shuffling, token packing/windows, artifact save/load.

use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct TextSample {
    pub source: String,
    pub text: String,
}

#[derive(Clone, Debug, Default)]
pub struct Dataset {
    pub samples: Vec<TextSample>,
}

impl Dataset {
    pub fn new() -> Self { Self { samples: Vec::new() } }

    pub fn push_text(&mut self, source: impl Into<String>, text: impl Into<String>) {
        let text = text.into();
        if !text.trim().is_empty() {
            self.samples.push(TextSample { source: source.into(), text });
        }
    }

    /// Load a single UTF-8 text file.
    pub fn load_text_file(path: &Path) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut ds = Self::new();
        ds.push_text(path.to_string_lossy(), text);
        Ok(ds)
    }

    /// Load all `.txt`/`.md`/`.rs`/`.py`/`.js` files from a directory (recursive).
    pub fn load_from_dir(root: &Path, exts: &[&str]) -> io::Result<Self> {
        let mut ds = Self::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let path = entry.path();
                if path.is_dir() {
                    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if name == ".git" || name == "target" { continue; }
                    stack.push(path);
                } else {
                    let ok = path.extension().and_then(|s| s.to_str())
                        .map(|e| exts.iter().any(|x| x.eq_ignore_ascii_case(e))).unwrap_or(false);
                    if ok {
                        if let Ok(text) = fs::read_to_string(&path) {
                            ds.push_text(path.to_string_lossy(), text);
                        }
                    }
                }
            }
        }
        ds.samples.sort_by(|a,b| a.source.cmp(&b.source));
        Ok(ds)
    }

    /// Stream lines from a file (iterator).
    pub fn stream_lines(path: &Path) -> io::Result<impl Iterator<Item = io::Result<String>>> {
        let f = fs::File::open(path)?;
        Ok(BufReader::new(f).lines())
    }

    pub fn len(&self) -> usize { self.samples.len() }
    pub fn is_empty(&self) -> bool { self.samples.is_empty() }
}

#[derive(Clone, Debug)]
pub struct SplitConfig {
    pub train_ratio: f32,
    pub val_ratio: f32,
    pub test_ratio: f32,
    pub seed: u64,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self { train_ratio: 0.8, val_ratio: 0.1, test_ratio: 0.1, seed: 42 }
    }
}

#[derive(Clone, Debug)]
pub struct DatasetSplit {
    pub train: Dataset,
    pub validation: Dataset,
    pub test: Dataset,
    pub total_passages: usize,
    pub unique_passages: usize,
    pub duplicate_passages_removed: usize,
    pub seed: u64,
    pub train_ratio: f32,
    pub val_ratio: f32,
    pub test_ratio: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SplitError {
    EmptyDataset,
    InvalidRatio(String),
    RatiosDoNotSumToOne { sum: f32 },
    ZeroSplit(String),
    DuplicateOnly,
}

impl std::fmt::Display for SplitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SplitError::EmptyDataset => write!(f, "dataset is empty"),
            SplitError::InvalidRatio(s) => write!(f, "invalid ratio: {s}"),
            SplitError::RatiosDoNotSumToOne { sum } => write!(f, "ratios must sum to 1.0 (got {sum})"),
            SplitError::ZeroSplit(s) => write!(f, "split would be empty: {s}"),
            SplitError::DuplicateOnly => write!(f, "dataset contains no unique passages after duplicate removal"),
        }
    }
}

impl std::error::Error for SplitError {}

fn normalize_for_dedup(text: &str) -> String {
    // Normalize line endings and trim trailing whitespace per line for duplicate detection only.
    // Original text is preserved.
    text.replace("\r\n", "\n").replace('\r', "\n")
        .lines()
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

impl Dataset {
    /// Split dataset into train/validation/test deterministically.
    /// Duplicate detection key: normalized line endings + trimmed trailing whitespace/outer whitespace.
    /// Policy: keep the first occurrence of each unique passage (by sorted source order as loaded), drop redundant copies.
    pub fn split(&self, config: &SplitConfig) -> Result<DatasetSplit, SplitError> {
        if self.samples.is_empty() { return Err(SplitError::EmptyDataset); }
        for (name, r) in [("train", config.train_ratio), ("validation", config.val_ratio), ("test", config.test_ratio)] {
            if !r.is_finite() || r < 0.0 { return Err(SplitError::InvalidRatio(format!("{name}={r}"))); }
        }
        let sum = config.train_ratio + config.val_ratio + config.test_ratio;
        if (sum - 1.0).abs() > 1e-4 { return Err(SplitError::RatiosDoNotSumToOne { sum }); }

        // Dedup (preserve first occurrence). Samples are expected to be in deterministic order (load_from_dir sorts).
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut unique: Vec<TextSample> = Vec::new();
        let mut dup_count: usize = 0;
        for s in &self.samples {
            let key = normalize_for_dedup(&s.text);
            if key.is_empty() { continue; }
            if seen.insert(key) {
                unique.push(s.clone());
            } else {
                dup_count += 1;
            }
        }
        let total_passages = self.samples.len();
        let unique_passages = unique.len();
        if unique.is_empty() { return Err(SplitError::DuplicateOnly); }

        // Deterministic shuffle of indices
        let mut indices: Vec<usize> = (0..unique.len()).collect();
        shuffle(&mut indices, config.seed);

        let n = unique.len();
        let mut n_train = ((n as f32) * config.train_ratio).round() as usize;
        let mut n_val = ((n as f32) * config.val_ratio).round() as usize;
        let mut n_test = n.saturating_sub(n_train + n_val);
        // Adjust to sum exactly to n
        if n_train + n_val > n { n_val = n.saturating_sub(n_train); n_test = 0; }
        if n_train + n_val + n_test != n { n_test = n.saturating_sub(n_train + n_val); }
        // Ensure non-empty splits when possible
        if n >= 3 {
            if n_train == 0 { n_train = 1; if n_val > 0 { n_val -= 1; } else if n_test > 0 { n_test -= 1; } }
            if n_val == 0 { if n_train > 1 { n_train -= 1; n_val = 1; } else if n_test > 1 { n_test -= 1; n_val = 1; } }
            if n_test == 0 { if n_train > 1 { n_train -= 1; n_test = 1; } else if n_val > 1 { n_val -= 1; n_test = 1; } }
            // re-balance sum
            let total = n_train + n_val + n_test;
            if total != n { n_train += n - total; }
        }
        if n_train == 0 { return Err(SplitError::ZeroSplit("train".into())); }
        if config.val_ratio > 0.0 && n_val == 0 { return Err(SplitError::ZeroSplit("validation".into())); }
        if config.test_ratio > 0.0 && n_test == 0 { return Err(SplitError::ZeroSplit("test".into())); }

        let mut train = Dataset::new();
        let mut validation = Dataset::new();
        let mut test = Dataset::new();
        for (i, idx) in indices.iter().enumerate() {
            let s = unique[*idx].clone();
            if i < n_train { train.samples.push(s); }
            else if i < n_train + n_val { validation.samples.push(s); }
            else { test.samples.push(s); }
        }
        let actual_train = train.len() as f32 / n as f32;
        let actual_val = validation.len() as f32 / n as f32;
        let actual_test = test.len() as f32 / n as f32;
        Ok(DatasetSplit {
            train, validation, test,
            total_passages,
            unique_passages,
            duplicate_passages_removed: dup_count,
            seed: config.seed,
            train_ratio: actual_train,
            val_ratio: actual_val,
            test_ratio: actual_test,
        })
    }
}

/// Deterministic shuffle (xorshift64*).
pub fn shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = if seed == 0 { 0x9E3779B97F4A7C15 } else { seed };
    let mut next_u64 = || {
        let mut x = state;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    };
    if items.len() <= 1 { return; }
    for i in (1..items.len()).rev() {
        let j = (next_u64() as usize) % (i + 1);
        items.swap(i, j);
    }
}

/// Pack token ids into fixed-length sequences (no padding; drops remainder).
pub fn pack_tokens(tokens: &[u32], seq_len: usize) -> Vec<Vec<u32>> {
    if seq_len == 0 { return Vec::new(); }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + seq_len <= tokens.len() {
        out.push(tokens[i..i+seq_len].to_vec());
        i += seq_len;
    }
    out
}

/// Sliding windows over token ids.
pub fn sliding_windows(tokens: &[u32], window: usize, stride: usize) -> Vec<Vec<u32>> {
    if window == 0 || stride == 0 { return Vec::new(); }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + window <= tokens.len() {
        out.push(tokens[i..i+window].to_vec());
        i += stride;
    }
    out
}

/// Batch fixed-size sequences.
pub fn batch_sequences<T: Clone>(items: &[T], batch_size: usize) -> Vec<Vec<T>> {
    if batch_size == 0 { return Vec::new(); }
    items.chunks(batch_size).map(|c| c.to_vec()).collect()
}

/// Tokenized dataset artifact (simple line-based format).
#[derive(Clone, Debug, Default)]
pub struct TokenDataset {
    pub sequences: Vec<Vec<u32>>,
}

impl TokenDataset {
    pub fn new(sequences: Vec<Vec<u32>>) -> Self { Self { sequences } }
    pub fn len(&self) -> usize { self.sequences.len() }
    pub fn is_empty(&self) -> bool { self.sequences.is_empty() }

    /// Save as plain text: one sequence per line, space-separated token ids.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut f = fs::File::create(path)?;
        for seq in &self.sequences {
            let line = seq.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" ");
            writeln!(f, "{}", line)?;
        }
        Ok(())
    }

    /// Load from plain text format.
    pub fn load(path: &Path) -> io::Result<Self> {
        let f = fs::File::open(path)?;
        let reader = BufReader::new(f);
        let mut sequences = Vec::new();
        for line in reader.lines() {
            let line = line?;
            let seq: Vec<u32> = line.split_whitespace().filter_map(|x| x.parse::<u32>().ok()).collect();
            if !seq.is_empty() { sequences.push(seq); }
        }
        Ok(Self { sequences })
    }
}

/// Build next-token pairs from packed sequences.
pub fn next_token_pairs(sequences: &[Vec<u32>]) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for seq in sequences {
        for w in seq.windows(2) {
            pairs.push((w[0] as usize, w[1] as usize));
        }
    }
    pairs
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp(name: &str) -> PathBuf {
        let n = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("alien_ds_{name}_{n}"))
    }

    #[test]
    fn load_shuffle_pack_batch_save_load() {
        let dir = tmp("data");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.txt"), "hello world\nhello rust\n").unwrap();
        fs::write(dir.join("b.txt"), "fn main() { println!(\"hi\"); }\n").unwrap();

        let ds = Dataset::load_from_dir(&dir, &["txt"]).unwrap();
        assert!(ds.len() >= 2);

        // fake tokenization (bytes) for pipeline test
        let mut tokens: Vec<u32> = ds.samples.iter().flat_map(|s| s.text.bytes().map(|b| b as u32)).collect();
        assert!(!tokens.is_empty());
        let before = tokens.clone();
        shuffle(&mut tokens, 42);
        // shuffle should permute (likely different) but keep same multiset length
        assert_eq!(tokens.len(), before.len());
        let mut s1 = tokens.clone(); s1.sort(); let mut s2 = before.clone(); s2.sort();
        assert_eq!(s1, s2);

        let packed = pack_tokens(&tokens, 8);
        assert!(!packed.is_empty());
        assert!(packed.iter().all(|s| s.len() == 8));

        let batches = batch_sequences(&packed, 4);
        assert!(!batches.is_empty());

        let td = TokenDataset::new(packed.clone());
        let path = dir.join("tokens.txt");
        td.save(&path).unwrap();
        let loaded = TokenDataset::load(&path).unwrap();
        assert_eq!(loaded.sequences, packed);

        let pairs = next_token_pairs(&packed);
        assert!(!pairs.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sliding_windows_work() {
        let tokens: Vec<u32> = (0..10).collect();
        let w = sliding_windows(&tokens, 4, 2);
        assert_eq!(w, vec![vec![0,1,2,3], vec![2,3,4,5], vec![4,5,6,7], vec![6,7,8,9]]);
    }

    fn sample_dataset(n: usize) -> Dataset {
        let mut ds = Dataset::new();
        for i in 0..n {
            ds.push_text(format!("s{i}.txt"), format!("passage number {i}"));
        }
        ds
    }

    #[test]
    fn split_default_80_10_10() {
        let ds = sample_dataset(100);
        let split = ds.split(&SplitConfig::default()).unwrap();
        assert_eq!(split.total_passages, 100);
        assert_eq!(split.unique_passages, 100);
        assert_eq!(split.duplicate_passages_removed, 0);
        assert_eq!(split.train.len() + split.validation.len() + split.test.len(), 100);
        assert_eq!(split.train.len(), 80);
        assert_eq!(split.validation.len(), 10);
        assert_eq!(split.test.len(), 10);
    }

    #[test]
    fn split_custom_ratios() {
        let ds = sample_dataset(20);
        let cfg = SplitConfig { train_ratio: 0.7, val_ratio: 0.2, test_ratio: 0.1, seed: 7 };
        let split = ds.split(&cfg).unwrap();
        assert_eq!(split.train.len(), 14);
        assert_eq!(split.validation.len(), 4);
        assert_eq!(split.test.len(), 2);
    }

    #[test]
    fn split_same_seed_identical() {
        let ds = sample_dataset(50);
        let cfg = SplitConfig { train_ratio: 0.8, val_ratio: 0.1, test_ratio: 0.1, seed: 123 };
        let a = ds.split(&cfg).unwrap();
        let b = ds.split(&cfg).unwrap();
        let a_ids: Vec<String> = a.train.samples.iter().map(|s| s.source.clone()).collect();
        let b_ids: Vec<String> = b.train.samples.iter().map(|s| s.source.clone()).collect();
        assert_eq!(a_ids, b_ids);
        assert_eq!(a.validation.samples.iter().map(|s| s.source.clone()).collect::<Vec<_>>(), b.validation.samples.iter().map(|s| s.source.clone()).collect::<Vec<_>>());
    }

    #[test]
    fn split_different_seed_differs_when_possible() {
        let ds = sample_dataset(50);
        let a = ds.split(&SplitConfig { seed: 1, ..Default::default() }).unwrap();
        let b = ds.split(&SplitConfig { seed: 2, ..Default::default() }).unwrap();
        let a_ids: Vec<String> = a.train.samples.iter().map(|s| s.source.clone()).collect();
        let b_ids: Vec<String> = b.train.samples.iter().map(|s| s.source.clone()).collect();
        assert_ne!(a_ids, b_ids);
    }

    #[test]
    fn split_removes_duplicates_and_prevents_crossing() {
        let mut ds = Dataset::new();
        for i in 0..10 { ds.push_text(format!("a{i}.txt"), format!("passage {i}")); }
        // add duplicates
        ds.push_text("dup1.txt", "passage 1");
        ds.push_text("dup2.txt", "passage 2\n"); // normalized same as passage 2
        let split = ds.split(&SplitConfig::default()).unwrap();
        assert_eq!(split.total_passages, 12);
        assert_eq!(split.unique_passages, 10);
        assert_eq!(split.duplicate_passages_removed, 2);
        let mut seen = std::collections::HashSet::new();
        for s in split.train.samples.iter().chain(split.validation.samples.iter()).chain(split.test.samples.iter()) {
            let key = super::normalize_for_dedup(&s.text);
            assert!(seen.insert(key), "duplicate crossed split boundary");
        }
    }

    #[test]
    fn split_invalid_ratios_and_empty() {
        let ds = sample_dataset(10);
        let err = ds.split(&SplitConfig { train_ratio: 0.7, val_ratio: 0.2, test_ratio: 0.2, seed: 1 }).unwrap_err();
        assert!(matches!(err, SplitError::RatiosDoNotSumToOne { .. }));
        let err = ds.split(&SplitConfig { train_ratio: -0.1, val_ratio: 0.5, test_ratio: 0.6, seed: 1 }).unwrap_err();
        assert!(matches!(err, SplitError::InvalidRatio(_)));
        let empty = Dataset::new();
        let err = empty.split(&SplitConfig::default()).unwrap_err();
        assert!(matches!(err, SplitError::EmptyDataset));
    }
}