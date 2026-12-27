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
}
