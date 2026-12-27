// llm-tokenizer crate - BPE tokenizer (Pure Rust)

use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpecialToken { Pad, Unk, Bos, Eos }

impl SpecialToken {
    pub fn as_str(&self) -> &'static str {
        match self { SpecialToken::Pad => "<pad>", SpecialToken::Unk => "<unk>", SpecialToken::Bos => "<bos>", SpecialToken::Eos => "<eos>" }
    }
}

#[derive(Clone, Debug)]
pub struct Tokenizer {
    pub vocab: HashMap<String, u32>,
    pub inv_vocab: BTreeMap<u32, String>,
    pub merges: Vec<(String, String)>,
    pub special: HashMap<SpecialToken, u32>,
    next_id: u32,
}

impl Tokenizer {
    pub fn new() -> Self {
        let mut t = Self { vocab: HashMap::new(), inv_vocab: BTreeMap::new(), merges: Vec::new(), special: HashMap::new(), next_id: 0 };
        for sp in [SpecialToken::Pad, SpecialToken::Unk, SpecialToken::Bos, SpecialToken::Eos] {
            let id = t.next_id; t.next_id += 1;
            t.vocab.insert(sp.as_str().to_string(), id);
            t.inv_vocab.insert(id, sp.as_str().to_string());
            t.special.insert(sp, id);
        }
        t
    }

    fn add_token(&mut self, tok: String) -> u32 {
        if let Some(&id) = self.vocab.get(&tok) { return id; }
        let id = self.next_id; self.next_id += 1;
        self.vocab.insert(tok.clone(), id);
        self.inv_vocab.insert(id, tok);
        id
    }

    /// Train BPE from corpus: learn `num_merges` merges.
    /// Preserves whitespace by operating on full character sequences.
    pub fn train(&mut self, corpus: &[&str], num_merges: usize) {
        // Build initial symbol sequences per "chunk" (split by lines to bound memory but keep newlines)
        let mut chunks: Vec<Vec<String>> = Vec::new();
        for text in corpus {
            // Keep all characters, including whitespace/newlines/tabs.
            let chars: Vec<String> = text.chars().map(|c| c.to_string()).collect();
            if !chars.is_empty() { chunks.push(chars); }
        }
        // Learn merges
        for _ in 0..num_merges {
            let mut pair_counts: HashMap<(String, String), usize> = HashMap::new();
            for chunk in &chunks {
                for i in 0..chunk.len().saturating_sub(1) {
                    let pair = (chunk[i].clone(), chunk[i + 1].clone());
                    *pair_counts.entry(pair).or_insert(0) += 1;
                }
            }
            let best = pair_counts.into_iter().max_by_key(|(_, c)| *c).map(|(p, _)| p);
            match best {
                Some(pair) => {
                    // apply merge
                    for chunk in &mut chunks {
                        *chunk = apply_merge(chunk, &pair);
                    }
                    self.merges.push(pair.clone());
                    let merged = format!("{}{}", pair.0, pair.1);
                    self.add_token(merged);
                }
                None => break,
            }
        }
        // Ensure all base chars are in vocab
        for text in corpus {
            for c in text.chars() {
                self.add_token(c.to_string());
            }
        }
        // Ensure all merged tokens exist
        for (a, b) in &self.merges.clone() {
            let merged = format!("{}{}", a, b);
            self.add_token(merged);
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() { return vec![self.special[&SpecialToken::Unk]]; }
        let mut symbols: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        for (a, b) in &self.merges {
            let mut i = 0;
            while i + 1 < symbols.len() {
                if symbols[i] == *a && symbols[i + 1] == *b {
                    symbols[i] = format!("{}{}", a, b);
                    symbols.remove(i + 1);
                } else {
                    i += 1;
                }
            }
        }
        let mut out = Vec::with_capacity(symbols.len());
        for sym in symbols {
            let id = self.vocab.get(&sym).copied().unwrap_or_else(|| self.special[&SpecialToken::Unk]);
            out.push(id);
        }
        if out.is_empty() { out.push(self.special[&SpecialToken::Unk]); }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            if let Some(tok) = self.inv_vocab.get(&id) {
                if tok == SpecialToken::Pad.as_str() || tok == SpecialToken::Bos.as_str() || tok == SpecialToken::Eos.as_str() {
                    continue;
                }
                if tok == SpecialToken::Unk.as_str() {
                    // keep visible marker? better to skip unknown marker in decode
                    // but preserve that something was unknown
                    s.push_str("\u{FFFD}");
                    continue;
                }
                s.push_str(tok);
            } else {
                s.push_str("\u{FFFD}");
            }
        }
        s
    }

    pub fn vocab_size(&self) -> usize { self.vocab.len() }
    pub fn bos(&self) -> u32 { self.special[&SpecialToken::Bos] }
    pub fn eos(&self) -> u32 { self.special[&SpecialToken::Eos] }
    pub fn pad(&self) -> u32 { self.special[&SpecialToken::Pad] }
    pub fn unk(&self) -> u32 { self.special[&SpecialToken::Unk] }

    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(path)?;
        writeln!(f, "next_id\t{}", self.next_id)?;
        writeln!(f, "#merges")?;
        for (a, b) in &self.merges {
            writeln!(f, "{}\t{}", esc(a), esc(b))?;
        }
        writeln!(f, "#vocab")?;
        for (id, tok) in &self.inv_vocab {
            writeln!(f, "{}\t{}", id, esc(tok))?;
        }
        Ok(())
    }

    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        let s = std::fs::read_to_string(path)?;
        let mut next_id: u32 = 0;
        let mut merges: Vec<(String, String)> = Vec::new();
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut inv_vocab: BTreeMap<u32, String> = BTreeMap::new();
        let mut section = "";
        for line in s.lines() {
            if line.starts_with("next_id\t") {
                next_id = line.split('\t').nth(1).unwrap_or("0").parse().unwrap_or(0);
                continue;
            }
            if line == "#merges" { section = "merges"; continue; }
            if line == "#vocab" { section = "vocab"; continue; }
            match section {
                "merges" => {
                    let mut parts = line.splitn(2, '\t');
                    if let (Some(a), Some(b)) = (parts.next(), parts.next()) { merges.push((unesc(a), unesc(b))); }
                }
                "vocab" => {
                    let mut parts = line.splitn(2, '\t');
                    if let (Some(id_s), Some(tok)) = (parts.next(), parts.next()) {
                        if let Ok(id) = id_s.parse::<u32>() {
                            let t = unesc(tok);
                            vocab.insert(t.clone(), id);
                            inv_vocab.insert(id, t);
                        }
                    }
                }
                _ => {}
            }
        }
        let mut special = HashMap::new();
        for sp in [SpecialToken::Pad, SpecialToken::Unk, SpecialToken::Bos, SpecialToken::Eos] {
            if let Some(&id) = vocab.get(sp.as_str()) { special.insert(sp, id); }
        }
        Ok(Self { vocab, inv_vocab, merges, special, next_id })
    }
}

fn apply_merge(word: &[String], pair: &(String, String)) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < word.len() {
        if i + 1 < word.len() && word[i] == pair.0 && word[i + 1] == pair.1 {
            out.push(format!("{}{}", pair.0, pair.1));
            i += 2;
        } else {
            out.push(word[i].clone());
            i += 1;
        }
    }
    out
}

fn esc(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
    out
}

fn unesc(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(x) => { out.push('\\'); out.push(x); }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

pub fn version() -> &'static str { env!("CARGO_PKG_VERSION") }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_encode_decode_roundtrip() {
        let mut tok = Tokenizer::new();
        let corpus = "Hello world\nThis is a test.\nfn add(a: i32, b: i32) -> i32 { a + b }\n";
        tok.train(&[corpus], 50);
        let ids = tok.encode(corpus);
        let dec = tok.decode(&ids);
        assert_eq!(dec, corpus);
    }

    #[test]
    fn roundtrip_preserves_whitespace_and_utf8() {
        let mut tok = Tokenizer::new();
        let corpus = "Hello  world\t tabs\nnewlines\nBrackets: []{}() quotes: \"' operators: +-*/ < >\nUTF8: café naïve ??\n";
        tok.train(&[corpus], 80);
        let ids = tok.encode(corpus);
        let dec = tok.decode(&ids);
        assert_eq!(dec, corpus);
    }

    #[test]
    fn specials() {
        let tok = Tokenizer::new();
        assert!(tok.vocab.contains_key("<bos>"));
        assert_eq!(tok.bos(), tok.vocab["<bos>"]);
    }
}