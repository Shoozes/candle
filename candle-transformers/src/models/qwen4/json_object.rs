//! Bounded raw JSON object selection over the pinned tokenizer's bytes.
use super::{
    model::serial::Generation,
    tokenizer::{Tokenizer, GENERATION_STOPS},
};
use candle::{bail, Result, Tensor};
use serde::{
    de::{self, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use std::{collections::HashSet, fmt};

pub const MAX_JSON_TOKENS: usize = 256;
const MAX_JSON_BYTES: usize = 128 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JsonStatus {
    Complete,
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JsonReason {
    Eos,
    TokenLimit,
    NoValidToken,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct JsonCompletion {
    pub format: &'static str,
    pub status: JsonStatus,
    pub reason: JsonReason,
    pub syntax_complete: bool,
    pub decision_count: usize,
    pub generated_tokens: usize,
    pub token_limit: usize,
    pub stop_token: Option<u32>,
}

// Consume values without materializing them, retaining unique decoded keys per object.
struct UniqueValue;
impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(UniqueVisitor)
    }
}
struct UniqueVisitor;
impl<'de> Visitor<'de> for UniqueVisitor {
    type Value = UniqueValue;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value with unique object keys")
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue)
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue)
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue)
    }
    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue)
    }
    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while seq.next_element::<UniqueValue>()?.is_some() {}
        Ok(UniqueValue)
    }
    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut keys = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key) {
                return Err(de::Error::custom("duplicate object key"));
            }
            map.next_value::<UniqueValue>()?;
        }
        Ok(UniqueValue)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prefix {
    Incomplete,
    Complete,
    Invalid,
}
fn classify(bytes: &[u8]) -> Prefix {
    match bytes
        .iter()
        .find(|&&b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
    {
        None => return Prefix::Incomplete,
        Some(b'{') => (),
        _ => return Prefix::Invalid,
    }
    let utf8_complete = match std::str::from_utf8(bytes) {
        Ok(_) => true,
        Err(error) if error.error_len().is_none() => false,
        Err(_) => return Prefix::Invalid,
    };
    match serde_json::from_slice::<UniqueValue>(bytes) {
        Ok(_) if utf8_complete => Prefix::Complete,
        Err(error) if error.is_eof() => Prefix::Incomplete,
        _ => Prefix::Invalid,
    }
}

#[derive(Default)]
pub(super) struct JsonObjectConstraint {
    bytes: Vec<u8>,
    complete: bool,
}
impl JsonObjectConstraint {
    pub(super) fn choose_token(
        &mut self,
        logits: &Tensor,
        tokenizer: &Tokenizer,
    ) -> Result<Option<u32>> {
        let scores = logits.to_dtype(candle::DType::F32)?.to_vec1::<f32>()?;
        if scores.len() != tokenizer.vocabulary_len() {
            bail!("qwen4 JSON object: vocabulary and logits differ")
        }
        self.choose(&scores, |token| tokenizer.ordinary_token_bytes(token))
    }

    fn choose<'a>(
        &mut self,
        scores: &[f32],
        token_bytes: impl Fn(u32) -> Option<&'a [u8]>,
    ) -> Result<Option<u32>> {
        if scores.iter().any(|score| !score.is_finite()) {
            bail!("qwen4 JSON object: nonfinite decision logits")
        }
        let mut best: Option<(u32, f32, Prefix)> = None;
        for (id, &score) in scores.iter().enumerate() {
            if best.is_some_and(|(_, previous, _)| score <= previous) {
                continue;
            }
            let id = id as u32;
            if self.complete {
                if GENERATION_STOPS.contains(&id) {
                    best = Some((id, score, Prefix::Complete));
                }
                continue;
            }
            if id >= super::tokenizer::PLE_HASH_EOS {
                continue;
            }
            let Some(bytes) = token_bytes(id) else {
                continue;
            };
            if bytes.is_empty() || self.bytes.len().saturating_add(bytes.len()) > MAX_JSON_BYTES {
                continue;
            }
            let old_len = self.bytes.len();
            self.bytes.extend_from_slice(bytes);
            let prefix = classify(&self.bytes);
            self.bytes.truncate(old_len);
            if prefix != Prefix::Invalid {
                best = Some((id, score, prefix));
            }
        }
        if let Some((id, _, prefix)) = best {
            if !self.complete {
                // This token's bytes were just validated above.
                if let Some(bytes) = token_bytes(id) {
                    self.bytes.extend_from_slice(bytes);
                }
                self.complete = prefix == Prefix::Complete;
            }
            Ok(Some(id))
        } else {
            Ok(None)
        }
    }

    pub(super) fn finish(
        &self,
        generation: &Generation,
        refused: bool,
        limit: usize,
    ) -> Result<JsonCompletion> {
        let generated_tokens =
            generation.tokens.len() + usize::from(generation.stop_token.is_some());
        let decision_count = generated_tokens + usize::from(refused);
        if limit == 0 || limit > MAX_JSON_TOKENS || decision_count > limit {
            bail!("qwen4 JSON object: invalid decision accounting")
        }
        let (status, reason) = if let Some(stop) = generation.stop_token {
            if refused || !self.complete || !GENERATION_STOPS.contains(&stop) {
                bail!("qwen4 JSON object: inconsistent stop")
            }
            (JsonStatus::Complete, JsonReason::Eos)
        } else if refused {
            (JsonStatus::Refused, JsonReason::NoValidToken)
        } else if decision_count == limit {
            (JsonStatus::Refused, JsonReason::TokenLimit)
        } else {
            bail!("qwen4 JSON object: missing terminal decision")
        };
        Ok(JsonCompletion {
            format: "json_object",
            status,
            reason,
            syntax_complete: self.complete,
            decision_count,
            generated_tokens,
            token_limit: limit,
            stop_token: generation.stop_token,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen4::model::serial::{generate_steps_with_refusal, GenerationStep};
    use candle::Device;

    #[test]
    fn json_object_prefix_controls() {
        for input in [
            "{}",
            " {\"a\":[null,true,1,-2.5,{\"b\":\"\\\"\\n\"}]}\n",
            "{\"a\":\"🌎\"}",
        ] {
            assert_eq!(classify(input.as_bytes()), Prefix::Complete, "{input}");
        }
        for input in ["", "{", "{\"a\":", "{\"a\":\"\\u00", "{\"a\": [1,"] {
            assert_eq!(classify(input.as_bytes()), Prefix::Incomplete, "{input}");
        }
        for input in [
            "```json\n{}",
            "prefix {}",
            "[]",
            "{}{}",
            "{\"a\":1,}",
            "{\"a\":1,\"\\u0061\":2}",
            "{\"a\":[{\"b\":1,\"b\":2}]}",
            "{\"a\":\"\n\"}",
            "{\"a\":\"\\q\"}",
        ] {
            assert_eq!(classify(input.as_bytes()), Prefix::Invalid, "{input}");
        }
        assert_eq!(classify(b"{\"a\":\"\xf0\x9f"), Prefix::Incomplete);
        assert_eq!(classify(b"{\"a\":\"\xf0\xff"), Prefix::Invalid);
    }

    fn synthetic(tokens: &[(u32, &[u8])]) -> Tokenizer {
        Tokenizer::synthetic_tokens(tokens).unwrap()
    }
    fn drive(
        tokenizer: &Tokenizer,
        decisions: &[u32],
        limit: usize,
    ) -> Result<(Generation, JsonCompletion)> {
        let mut constraint = JsonObjectConstraint::default();
        let mut next = 0;
        let (generation, refused) =
            generate_steps_with_refusal(&[1, 2, 3], limit, 2, true, |_, step| {
                if step == GenerationStep::Prefill {
                    return Ok((None, 0));
                }
                let mut scores = vec![-10f32; tokenizer.vocabulary_len()];
                scores[decisions[next] as usize] = 10.;
                if next == 0 {
                    scores[7] = 20.;
                } // high but invalid opening Markdown token
                if next + 1 < decisions.len() {
                    scores[GENERATION_STOPS[0] as usize] = 30.;
                }
                next += 1;
                let logits = Tensor::from_vec(scores, tokenizer.vocabulary_len(), &Device::Cpu)?;
                Ok((constraint.choose_token(&logits, tokenizer)?, 0))
            })?;
        let completion = constraint.finish(&generation, refused, limit)?;
        Ok((generation, completion))
    }

    #[test]
    fn json_object_generation_decoder_and_fresh_request() -> Result<()> {
        let tokenizer = synthetic(&[
            (0, b"{\"a\":\""),
            (1, b"\xf0\x9f"),
            (2, b"\x8c\x8e"),
            (3, b"\\\"\"}"),
            (7, b"```json"),
        ]);
        let decisions = [0, 1, 2, 3, GENERATION_STOPS[0]];
        let (first, receipt) = drive(&tokenizer, &decisions, 5)?;
        assert_eq!(first.tokens, [0, 1, 2, 3]);
        assert_eq!(tokenizer.decode(&first.tokens)?, "{\"a\":\"🌎\\\"\"}");
        assert_eq!(
            (
                receipt.status,
                receipt.reason,
                receipt.decision_count,
                receipt.generated_tokens
            ),
            (JsonStatus::Complete, JsonReason::Eos, 5, 5)
        );
        assert_eq!(drive(&tokenizer, &decisions, 5)?, (first, receipt));
        Ok(())
    }

    #[test]
    fn json_object_selection_and_wire_completion_controls() -> Result<()> {
        let tokenizer = synthetic(&[
            (0, b"{\"a\":1,"),
            (1, b"\"a\":2}"),
            (2, b"\"b\":2}"),
            (3, b"\"c\":2}"),
        ]);
        let mut constraint = JsonObjectConstraint::default();
        let mut scores = vec![-10f32; tokenizer.vocabulary_len()];
        scores[0] = 5.;
        scores[GENERATION_STOPS[0] as usize] = 100.;
        let decide = |constraint: &mut JsonObjectConstraint, scores: Vec<f32>| {
            let logits = Tensor::from_vec(scores, tokenizer.vocabulary_len(), &Device::Cpu)?;
            constraint.choose_token(&logits, &tokenizer)
        };
        assert_eq!(decide(&mut constraint, scores.clone())?, Some(0));
        scores[1] = 30.; // Duplicate key is forbidden even at higher score.
        scores[2] = 20.;
        scores[3] = 20.; // Tie resolves to the lower token ID.
        assert_eq!(decide(&mut constraint, scores.clone())?, Some(2));
        assert_eq!(
            decide(&mut constraint, scores.clone())?,
            Some(GENERATION_STOPS[0])
        );
        let generation = Generation {
            tokens: vec![0, 2],
            stop_token: Some(GENERATION_STOPS[0]),
            packed_shared_down_matmuls: 0,
        };
        let completed = constraint.finish(&generation, false, 3)?;
        assert_eq!(
            serde_json::to_value(completed).unwrap(),
            serde_json::json!({
                "format": "json_object", "status": "complete", "reason": "eos", "syntax_complete": true,
                "decision_count": 3, "generated_tokens": 3, "token_limit": 3, "stop_token": GENERATION_STOPS[0]
            })
        );
        assert!(constraint.finish(&generation, false, 257).is_err());
        scores[0] = f32::NAN;
        assert!(decide(&mut constraint, scores).is_err());
        Ok(())
    }

    #[test]
    fn json_object_cap_and_refusal() -> Result<()> {
        let tokenizer = synthetic(&[(0, b"{"), (1, b" "), (2, b"}"), (7, b"```json")]);
        let mut decisions = vec![0];
        decisions.extend([1; 253]);
        decisions.push(2);
        decisions.push(GENERATION_STOPS[0]);
        let (first, complete) = drive(&tokenizer, &decisions, 256)?;
        assert_eq!(first.tokens.len(), 255);
        assert_eq!(
            (complete.status, complete.decision_count),
            (JsonStatus::Complete, 256)
        );
        let (_, cap) = drive(&tokenizer, &decisions, 255)?;
        assert_eq!(
            (cap.status, cap.reason, cap.syntax_complete, cap.stop_token),
            (JsonStatus::Refused, JsonReason::TokenLimit, true, None)
        );
        let (_, incomplete) = drive(&tokenizer, &decisions, 2)?;
        assert_eq!(
            (incomplete.status, incomplete.syntax_complete),
            (JsonStatus::Refused, false)
        );
        let empty = synthetic(&[(7, b"```json")]);
        let (_, refusal) = drive(&empty, &[7], 256)?;
        assert_eq!(
            (
                refusal.status,
                refusal.reason,
                refusal.decision_count,
                refusal.generated_tokens
            ),
            (JsonStatus::Refused, JsonReason::NoValidToken, 1, 0)
        );
        Ok(())
    }
}
