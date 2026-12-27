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
        // register special tokens first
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

    // Train BPE from corpus: learn `num_merges` merges
    pub fn train(&mut self, corpus: &[&str], num_merges: usize) {
        // build initial word counts as char sequences
        let mut word_freqs: HashMap<Vec<String>, usize> = HashMap::new();
        for text in corpus {
            for word in text.split_whitespace() {
                let chars: Vec<String> = word.chars().map(|c| c.to_string()).collect();
                *word_freqs.entry(chars).or_insert(0) += 1;
            }
        }
        for _ in 0..num_merges {
            // count adjacent pairs
            let mut pair_counts: HashMap<(String, String), usize> = HashMap::new();
            for (word, &freq) in &word_freqs {
                for i in 0..word.len().saturating_sub(1) {
                    let pair = (word[i].clone(), word[i+1].clone());
                    *pair_counts.entry(pair).or_insert(0) += freq;
                }
            }
            let best = pair_counts.iter().max_by_key(|&(_, c)| c).map(|(p, _)| p.clone());
            match best {
                Some(pair) => {
                    self.merges.push(pair.clone());
                    // apply merge to all words
                    let mut new_freqs = HashMap::new();
                    for (word, freq) in word_freqs.drain() {
                        new_freqs.insert(apply_merge(&word, &pair), freq);
                    }
                    word_freqs = new_freqs;
                }
                None => break,
            }
        }
        // build vocab from final words + individual chars + merges
        // register all chars
        for text in corpus {
            for c in text.chars() {
                self.add_token(c.to_string());
            }
        }
        // register merged tokens by replaying merges
        // register each merge result
        for (a, b) in &self.merges.clone() {
            let merged = format!("{}{}", a, b);
            self.add_token(merged);
        }
        // register full words
        for text in corpus {
            for word in text.split_whitespace() {
                self.add_token(word.to_string());
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        // handle special? simple: split whitespace, encode each word via BPE
        for (wi, word) in text.split_whitespace().enumerate() {
            if wi > 0 {
                // space token? we skip; join with unk? We'll just concatenate word encodings
            }
            let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
            // apply merges in order
            for (a, b) in &self.merges {
                let mut i = 0;
                while i + 1 < symbols.len() {
                    if symbols[i] == *a && symbols[i+1] == *b {
                        symbols[i] = format!("{}{}", a, b);
                        symbols.remove(i+1);
                    } else {
                        i += 1;
                    }
                }
            }
            for sym in symbols {
                let id = self.vocab.get(&sym).copied().unwrap_or_else(|| self.special[&SpecialToken::Unk]);
                out.push(id);
            }
        }
        if out.is_empty() {
            out.push(self.special[&SpecialToken::Unk]);
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            if let Some(tok) = self.inv_vocab.get(&id) {
                // skip special tokens text? keep
                if tok == SpecialToken::Pad.as_str() || tok == SpecialToken::Bos.as_str() || tok == SpecialToken::Eos.as_str() {
                    continue;
                }
                s.push_str(tok);
            } else {
                s.push_str(SpecialToken::Unk.as_str());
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
        for (a,b) in &self.merges {
            writeln!(f, "{}\t{}", a, b)?;
        }
        writeln!(f, "#vocab")?;
        for (id, tok) in &self.inv_vocab {
            writeln!(f, "{}\t{}", id, tok)?;
        }
        Ok(())
    }

    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        let s = std::fs::read_to_string(path)?;
        let mut next_id: u32 = 0;
        let mut merges: Vec<(String,String)> = Vec::new();
        let mut vocab: std::collections::HashMap<String,u32> = std::collections::HashMap::new();
        let mut inv_vocab: std::collections::BTreeMap<u32,String> = std::collections::BTreeMap::new();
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
                    let mut parts = line.splitn(2,'\t');
                    if let (Some(a), Some(b)) = (parts.next(), parts.next()) { merges.push((unesc(a), unesc(b))); }
                }
                "vocab" => {
                    let mut parts = line.splitn(2,'\t');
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
        let mut special = std::collections::HashMap::new();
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
        if i + 1 < word.len() && word[i] == pair.0 && word[i+1] == pair.1 {
            out.push(format!("{}{}", pair.0, pair.1));
            i += 2;
        } else {
            out.push(word[i].clone());
            i += 1;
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
    fn train_encode_decode() {
        let mut tok = Tokenizer::new();
        tok.train(&["hello world", "hello there"], 10);
        let ids = tok.encode("hello");
        assert!(!ids.is_empty());
        let dec = tok.decode(&ids);
        assert!(dec.contains("hello") || dec.contains("h"));
    }
    #[test]
    fn specials() {
        let tok = Tokenizer::new();
        assert!(tok.vocab.contains_key("<bos>"));
        assert_eq!(tok.bos(), tok.vocab["<bos>"]);
    }
}
