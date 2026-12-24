use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

pub const SPECIAL_NEUTRALIZATION_MAP: &[(&str, &str)] = &[
    ("<|im_start|>", "<\\|im_start\\|>"),
    ("<|im_end|>", "<\\|im_end\\|>"),
    ("<untrusted_code>", "<\\untrusted_code>"),
    ("</untrusted_code>", "<\\/untrusted_code>"),
    ("<untrusted_log>", "<\\untrusted_log>"),
    ("</untrusted_log>", "<\\/untrusted_log>"),
    ("<untrusted_example>", "<\\untrusted_example>"),
    ("</untrusted_example>", "<\\/untrusted_example>"),
    ("<|endoftext|>", "<\\|endoftext\\|>"),
    ("<|pad|>", "<\\|pad\\|>"),
];

#[derive(Debug, Deserialize)]
struct HfTokenizerFile {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfBpeModel,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: usize,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct HfBpeModel {
    vocab: HashMap<String, usize>,
    merges: Vec<String>,
}

fn gpt2_bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1u8..=0xACu8)
        .chain(0xAEu8..=0xFFu8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255 {
        let b_u8 = b as u8;
        if !bs.contains(&b_u8) {
            bs.push(b_u8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).unwrap_or('\u{FFFD}');
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

fn pre_tokenize_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")
            .unwrap()
    })
}

/// Pure-Rust Byte-Level BPE tokenizer compatible with HuggingFace `tokenizer.json`.
pub struct GuardianNativeTokenizer {
    vocab: HashMap<String, usize>,
    id_to_tok: Vec<String>,
    bpe_ranks: HashMap<(String, String), usize>,
    added_tokens: Vec<(String, usize, bool)>,
    pub special_ids: HashSet<usize>,
    pub eos_token_id: Option<usize>,
    pub pad_token_id: Option<usize>,
    pub vocab_size: usize,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
}

impl GuardianNativeTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read tokenizer {}: {e}", path.display()))?;
        let parsed: HfTokenizerFile = serde_json::from_str(&raw)
            .map_err(|e| format!("Failed to parse tokenizer JSON: {e}"))?;

        let mut vocab = parsed.model.vocab;
        let mut added = Vec::new();
        let mut special_ids = HashSet::new();

        for at in parsed.added_tokens {
            vocab.entry(at.content.clone()).or_insert(at.id);
            if at.special {
                special_ids.insert(at.id);
            }
            added.push((at.content, at.id, at.special));
        }
        // Longest added tokens first so prefix overlaps match cleanly.
        added.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let max_id = vocab.values().copied().max().unwrap_or(0);
        let vocab_size = vocab.len().max(max_id + 1);
        let mut id_to_tok = vec![String::new(); vocab_size];
        for (tok, id) in &vocab {
            if *id < id_to_tok.len() {
                id_to_tok[*id] = tok.clone();
            }
        }

        let mut bpe_ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, line) in parsed.model.merges.into_iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                bpe_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let eos_token_id = vocab.get("<|endoftext|>").copied();
        let pad_token_id = vocab.get("<|pad|>").copied();
        let (b2u, u2b) = gpt2_bytes_to_unicode();

        Ok(Self {
            vocab,
            id_to_tok,
            bpe_ranks,
            added_tokens: added,
            special_ids,
            eos_token_id,
            pad_token_id,
            vocab_size,
            b2u,
            u2b,
        })
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }
        loop {
            let mut best_pair: Option<(String, String)> = None;
            let mut best_rank = usize::MAX;
            for i in 0..word.len().saturating_sub(1) {
                let pair = (word[i].clone(), word[i + 1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&pair) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some(pair);
                    }
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    new_word.push(format!("{first}{second}"));
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
            if word.len() <= 1 {
                break;
            }
        }
        word
    }

    fn encode_segment(&self, text: &str, out: &mut Vec<usize>) {
        let re = pre_tokenize_regex();
        for m in re.find_iter(text).flatten() {
            let piece: String = m
                .as_str()
                .as_bytes()
                .iter()
                .map(|&b| self.b2u[b as usize])
                .collect();
            for sub in self.bpe(&piece) {
                if let Some(&id) = self.vocab.get(&sub) {
                    out.push(id);
                } else if let Some(unk) = self.eos_token_id {
                    out.push(unk);
                }
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, usize)> = None;
            for (tok, id, _) in &self.added_tokens {
                if let Some(pos) = rest.find(tok.as_str()) {
                    if earliest.is_none_or(|(best_pos, _, _)| pos < best_pos) {
                        earliest = Some((pos, tok.len(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_segment(&rest[..pos], &mut ids);
                    }
                    ids.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_segment(rest, &mut ids);
                    break;
                }
            }
        }
        ids
    }

    /// Anti-injection encoding: neutralizes control delimiters and strips any special IDs.
    pub fn encode_untrusted(&self, untrusted_text: &str) -> Vec<usize> {
        let mut sanitized = untrusted_text.to_string();
        for (raw, escaped) in SPECIAL_NEUTRALIZATION_MAP {
            sanitized = sanitized.replace(raw, escaped);
        }
        self.encode(&sanitized)
            .into_iter()
            .filter(|id| !self.special_ids.contains(id))
            .collect()
    }

    pub fn decode(&self, token_ids: &[usize], skip_special_tokens: bool) -> String {
        let mut raw_bytes: Vec<u8> = Vec::new();
        let mut out = String::new();

        let flush_bytes = |bytes: &mut Vec<u8>, dst: &mut String| {
            if !bytes.is_empty() {
                dst.push_str(&String::from_utf8_lossy(bytes));
                bytes.clear();
            }
        };

        for &id in token_ids {
            if skip_special_tokens && self.special_ids.contains(&id) {
                continue;
            }
            let Some(tok) = self.id_to_tok.get(id) else {
                continue;
            };
            if self.special_ids.contains(&id) {
                flush_bytes(&mut raw_bytes, &mut out);
                out.push_str(tok);
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.u2b.get(&ch) {
                    raw_bytes.push(b);
                } else {
                    flush_bytes(&mut raw_bytes, &mut out);
                    out.push(ch);
                }
            }
        }
        flush_bytes(&mut raw_bytes, &mut out);
        out
    }
}
