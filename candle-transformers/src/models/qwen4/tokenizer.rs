//! Native, pinned Qwen4 BPE and text prompt encoding.

use candle::{bail, Error, Result};
use fancy_regex::Regex;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::io::Read;
use std::path::Path;

#[path = "tokenizer_chat.rs"]
mod chat;

pub const PLE_HASH_EOS: u32 = 248044;
pub const GENERATION_STOPS: [u32; 2] = [248046, PLE_HASH_EOS];
const BASE: u32 = PLE_HASH_EOS;
const VOCAB: u32 = 248320;
const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub struct Tokenizer {
    ranks: HashMap<Vec<u8>, u32>,
    token_bytes: Vec<Vec<u8>>,
    specials: HashMap<String, u32>,
    regex: Regex,
}

impl Tokenizer {
    /// Load the exact released vocabulary and tokenizer config, each checked
    /// against the repository's checkpoint pin before parsing.
    pub fn load(vocab_path: &Path, config_path: &Path) -> Result<Self> {
        let decode = |raw: &str| serde_json::from_str::<Value>(raw).map_err(Error::wrap);
        let model = decode(include_str!("../../../../docs/qwen4/sources.lock.json"))?;
        let lock = decode(include_str!("../../../../docs/qwen4/tokenizer.lock.json"))?;
        if lock["model_repo"] != model["model_repo"]
            || lock["model_revision"] != model["model_revision"]
        {
            bail!("qwen4 tokenizer: model and vocabulary pins differ")
        }
        let ranks = pinned(vocab_path, &lock["vocabulary"])?;
        let config = pinned(
            config_path,
            &model["artifacts"]["checkpoint/tokenizer_config.json"],
        )?;
        let config: Value = serde_json::from_slice(&config).map_err(Error::wrap)?;
        let defined = config["added_tokens_decoder"]
            .as_object()
            .ok_or_else(|| invalid("missing special tokens"))?;
        let mut specials = HashMap::new();
        let mut token_bytes = vec![Vec::new(); VOCAB as usize];
        for id in BASE..VOCAB {
            let entry = defined.get(&id.to_string());
            let content = match entry {
                Some(entry) => entry["content"]
                    .as_str()
                    .ok_or_else(|| invalid("invalid special token"))?
                    .to_owned(),
                None => format!("<|reserved_token_{id}|>"),
            };
            if content.is_empty() || specials.insert(content.clone(), id).is_some() {
                bail!("qwen4 tokenizer: empty or duplicate special token")
            }
            token_bytes[id as usize] = content.into_bytes();
        }
        let regex = Regex::new(PATTERN).map_err(Error::wrap)?;
        let mut table = HashMap::with_capacity(BASE as usize);
        for line in std::str::from_utf8(&ranks).map_err(Error::wrap)?.lines() {
            let (encoded, rank) = line
                .split_once(' ')
                .ok_or_else(|| invalid("invalid BPE row"))?;
            let rank = rank.parse::<u32>().map_err(Error::wrap)?;
            let bytes = base64(encoded)?;
            if rank >= BASE
                || bytes.is_empty()
                || !token_bytes[rank as usize].is_empty()
                || table.insert(bytes.clone(), rank).is_some()
            {
                bail!("qwen4 tokenizer: invalid or duplicate BPE rank")
            }
            token_bytes[rank as usize] = bytes;
        }
        if table.len() != BASE as usize || (0..=255).any(|byte| !table.contains_key(&[byte][..])) {
            bail!("qwen4 tokenizer: incomplete byte vocabulary")
        }
        Ok(Self {
            ranks: table,
            token_bytes,
            specials,
            regex,
        })
    }

    /// Encode one unpadded text prompt JSON using publisher segment boundaries.
    pub fn encode_prompt(&self, prompt_json: &str) -> Result<Vec<u32>> {
        if prompt_json.len() > 2 * 1024 * 1024 {
            bail!("qwen4 tokenizer: prompt exceeds byte limit")
        }
        let segments = chat::render(prompt_json)?;
        let mut output = Vec::new();
        for (text, control) in segments {
            self.encode_segment(&text, control, &mut output)?;
        }
        Ok(output)
    }

    pub(super) fn ordinary_token_bytes(&self, token: u32) -> Option<&[u8]> {
        (token < BASE)
            .then(|| self.token_bytes.get(token as usize))
            .flatten()
            .map(Vec::as_slice)
    }

    pub(super) fn vocabulary_len(&self) -> usize {
        self.token_bytes.len()
    }

    /// Decode after concatenating token bytes so split UTF-8 sequences survive.
    /// Like the publisher tokenizer, replace incomplete UTF-8 with U+FFFD.
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &token in tokens {
            let value = self
                .token_bytes
                .get(token as usize)
                .ok_or_else(|| invalid("token to decode is outside the vocabulary"))?;
            bytes.extend_from_slice(value);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    #[cfg(test)]
    pub(super) fn synthetic_tokens(entries: &[(u32, &[u8])]) -> Result<Self> {
        let mut token_bytes = vec![Vec::new(); VOCAB as usize];
        for &(id, bytes) in entries {
            token_bytes[id as usize] = bytes.to_vec();
        }
        Ok(Self {
            ranks: HashMap::new(),
            token_bytes,
            specials: HashMap::new(),
            regex: Regex::new(PATTERN).map_err(Error::wrap)?,
        })
    }

    #[cfg(test)]
    pub(super) fn is_special_id(token: u32) -> bool {
        (BASE..VOCAB).contains(&token)
    }

    fn encode_segment(&self, mut text: &str, control: bool, output: &mut Vec<u32>) -> Result<()> {
        if !control {
            return self.ordinary(text, output);
        }
        loop {
            let next = self
                .specials
                .iter()
                .filter_map(|(token, &id)| {
                    text.find(token)
                        .map(|offset| (offset, Reverse(token.len()), id))
                })
                .min();
            let Some((offset, Reverse(len), id)) = next else {
                break;
            };
            self.ordinary(&text[..offset], output)?;
            output.push(id);
            text = &text[offset + len..];
        }
        self.ordinary(text, output)
    }

    fn ordinary(&self, text: &str, output: &mut Vec<u32>) -> Result<()> {
        let mut end = 0;
        for word in self.regex.find_iter(text) {
            let word = word.map_err(Error::wrap)?;
            if word.start() != end {
                bail!("qwen4 tokenizer: pretokenizer left an unmatched byte")
            }
            self.bpe(word.as_str().as_bytes(), output)?;
            end = word.end();
        }
        if end != text.len() {
            bail!("qwen4 tokenizer: incomplete pretokenization")
        }
        Ok(())
    }

    fn bpe(&self, bytes: &[u8], output: &mut Vec<u32>) -> Result<()> {
        if let Some(&id) = self.ranks.get(bytes) {
            output.push(id);
            return Ok(());
        }
        let n = bytes.len();
        let mut prev: Vec<_> = (0..n).map(|i| i.checked_sub(1)).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut live = vec![true; n];
        let mut heap = BinaryHeap::new();
        let pair = |left: usize, next: &[usize], heap: &mut BinaryHeap<_>| {
            let right = next[left];
            if right < n {
                let end = next[right];
                if let Some(&rank) = self.ranks.get(&bytes[left..end]) {
                    heap.push(Reverse((rank, left, right, end)));
                }
            }
        };
        for left in 0..n.saturating_sub(1) {
            pair(left, &next, &mut heap);
        }
        while let Some(Reverse((_, left, right, end))) = heap.pop() {
            if !live[left] || next[left] != right || next[right] != end {
                continue;
            }
            live[right] = false;
            next[left] = end;
            if end < n {
                prev[end] = Some(left);
            }
            if let Some(prior) = prev[left] {
                pair(prior, &next, &mut heap);
            }
            pair(left, &next, &mut heap);
        }
        let mut start = 0;
        while start < n {
            let end = next[start];
            output.push(
                *self
                    .ranks
                    .get(&bytes[start..end])
                    .ok_or_else(|| invalid("missing BPE token"))?,
            );
            start = end;
        }
        Ok(())
    }
}

fn pinned(path: &Path, record: &Value) -> Result<Vec<u8>> {
    let len = record["bytes"]
        .as_u64()
        .filter(|len| *len > 0 && *len <= 8 * 1024 * 1024)
        .ok_or_else(|| invalid("invalid pinned asset length"))?;
    let hash = record["sha256"]
        .as_str()
        .ok_or_else(|| invalid("missing pinned asset digest"))?;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(Error::wrap)?
        .take(len + 1)
        .read_to_end(&mut bytes)
        .map_err(Error::wrap)?;
    if bytes.len() as u64 != len || format!("{:x}", Sha256::digest(&bytes)) != hash {
        bail!(
            "qwen4 tokenizer: pinned asset identity differs at {}",
            path.display()
        )
    }
    Ok(bytes)
}

fn base64(text: &str) -> Result<Vec<u8>> {
    if !text.len().is_multiple_of(4) {
        bail!("qwen4 tokenizer: invalid base64 rank")
    }
    let mut values = Vec::with_capacity(text.len() / 4 * 3);
    let mut pending = 0u32;
    let mut bits = 0;
    for byte in text.trim_end_matches('=').bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => bail!("qwen4 tokenizer: invalid base64 rank byte"),
        };
        pending = (pending << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            values.push((pending >> bits) as u8);
        }
    }
    Ok(values)
}

fn invalid(message: &str) -> Error {
    Error::Msg(format!("qwen4 tokenizer: {message}"))
}

#[cfg(test)]
#[path = "tokenizer_tests.rs"]
mod tests;
