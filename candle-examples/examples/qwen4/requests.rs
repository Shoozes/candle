//! Bounded local requests. Each record supplies its complete prompt. Only
//! an explicitly enabled token prefix can be reused across records.
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::time::Instant;

const MAX_LINE: u64 = 2 * super::document::MAX_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ResponseFormat {
    JsonObject,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub(super) prompt: String,
    pub(super) document: Option<String>,
    pub(super) response_format: Option<ResponseFormat>,
    #[serde(skip)]
    pub(super) wire_sha256: Option<String>,
}

pub(super) fn open(path: &Path) -> Result<Box<dyn BufRead>> {
    Ok(if path == Path::new("-") {
        Box::new(io::stdin().lock())
    } else {
        Box::new(BufReader::new(
            std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?,
        ))
    })
}

pub(super) fn read(reader: &mut dyn BufRead, trace: bool) -> Result<Option<Request>> {
    let mut buf = Vec::new();
    if reader.take(MAX_LINE + 1).read_until(b'\n', &mut buf)? == 0 {
        return Ok(None);
    }
    ensure!(
        buf.len() as u64 <= MAX_LINE,
        "JSONL record exceeds {MAX_LINE} bytes"
    );
    let mut request: Request =
        serde_json::from_slice(&buf).context("expected one JSONL prompt and optional document")?;
    if trace {
        ensure!(
            request.response_format.is_none(),
            "request events require greedy text"
        );
        request.wire_sha256 = Some(format!("{:x}", Sha256::digest(&buf)));
    }
    ensure!(
        !request.prompt.trim().is_empty() && !request.prompt.contains('\0'),
        "expected a nonempty prompt without NUL bytes"
    );
    Ok(Some(request))
}

/// Events on stderr are provisional. Only the reset-verified stdout record
/// can commit a result. Keep the wire identity even for identical token IDs.
pub(super) struct Events<W> {
    writer: W,
    index: u64,
    digest: String,
    decision: usize,
    start: Instant,
}

impl<W: Write> Events<W> {
    pub(super) fn acknowledge(
        writer: W,
        index: u64,
        digest: String,
        ids: &[u32],
        position: usize,
        prefix_enabled: bool,
    ) -> Result<Self> {
        ensure!(
            position == 0 && !prefix_enabled,
            "worker context is not isolated"
        );
        let mut input = Sha256::new();
        for id in ids {
            input.update(id.to_le_bytes());
        }
        let mut events = Self {
            writer,
            index,
            digest,
            decision: 0,
            start: Instant::now(),
        };
        events.emit(serde_json::json!({
            "event":"acknowledged", "position_before":position, "prefix_reuse_enabled":prefix_enabled,
            "prompt_ids_sha256":format!("{:x}", input.finalize()),
        }))?;
        Ok(events)
    }

    fn emit(&mut self, mut value: serde_json::Value) -> io::Result<()> {
        value["pid"] = std::process::id().into();
        value["request_index"] = self.index.into();
        value["request_sha256"] = self.digest.as_str().into();
        writeln!(self.writer, "{value}")?;
        self.writer.flush()
    }

    pub(super) fn selected(&mut self, token: u32) -> io::Result<()> {
        self.emit(serde_json::json!({
            "event":"decision", "decision_index":self.decision, "token_id":token,
            "elapsed_us":self.start.elapsed().as_micros()
        }))?;
        self.decision += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_bind_the_wire_bytes_and_real_decision_order() -> Result<()> {
        let raw = b"{\"prompt\":\"one\"}\n";
        let first = read(&mut &raw[..], true)?.unwrap();
        let digest = first.wire_sha256.unwrap();
        assert_eq!(digest, format!("{:x}", Sha256::digest(raw)));
        let other = read(&mut &b"{\"prompt\":\"one\"}\r\n"[..], true)?.unwrap();
        assert_ne!(other.wire_sha256.as_ref(), Some(&digest));
        let mut buf = Vec::new();
        let mut events = Events::acknowledge(&mut buf, 3, digest.clone(), &[1, 256], 0, false)?;
        events.selected(19)?;
        events.selected(248046)?;
        let rows = std::str::from_utf8(&buf)?
            .lines()
            .map(serde_json::from_str::<serde_json::Value>)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(rows.len(), 3);
        assert!(rows.iter().all(|row| row["pid"] == std::process::id()
            && row["request_sha256"] == digest
            && row["request_index"] == 3));
        assert_eq!(rows[0]["event"], "acknowledged");
        assert_eq!(
            rows[0]["prompt_ids_sha256"],
            format!("{:x}", Sha256::digest([1, 0, 0, 0, 0, 1, 0, 0]))
        );
        for (i, token) in [19, 248046].iter().enumerate() {
            assert_eq!(rows[i + 1]["decision_index"], i);
            assert_eq!(rows[i + 1]["token_id"], *token);
        }
        Ok(())
    }

    #[test]
    fn events_refuse_unbound_or_reused_state_before_ack() {
        let mut buf = Vec::new();
        for (position, prefix) in [(4, false), (0, true)] {
            assert!(
                Events::acknowledge(&mut buf, 0, String::new(), &[1], position, prefix).is_err()
            );
        }
        assert!(buf.is_empty());
        for text in [
            r#"{"prompt":"one","response_format":"json_object"}"#,
            r#"{"prompt":"one","wire_sha256":"forged"}"#,
        ] {
            assert!(read(&mut text.as_bytes(), true).is_err());
        }
    }
    #[test]
    fn two_independent_records_and_eof() -> Result<()> {
        let mut bytes =
            &b"{\"prompt\":\"one\",\"document\":\"first\\n\\nsecond\"}\r\n{\"prompt\":\"two\"}"[..];
        let one = read(&mut bytes, false)?.unwrap();
        assert!(one.wire_sha256.is_none());
        assert_eq!(one.prompt, "one");
        assert_eq!(one.document.as_deref(), Some("first\n\nsecond"));
        let two = read(&mut bytes, false)?.unwrap();
        assert_eq!(two.prompt, "two");
        assert!(two.document.is_none());
        assert!(one.response_format.is_none() && two.response_format.is_none());
        assert!(read(&mut bytes, false)?.is_none());
        Ok(())
    }

    #[test]
    fn json_object_is_an_explicit_per_record_opt_in() -> Result<()> {
        let mut bytes =
            &b"{\"prompt\":\"one\",\"response_format\":\"json_object\"}\n{\"prompt\":\"two\"}"[..];
        assert_eq!(
            read(&mut bytes, false)?.unwrap().response_format,
            Some(ResponseFormat::JsonObject)
        );
        assert!(read(&mut bytes, false)?.unwrap().response_format.is_none());
        Ok(())
    }

    #[test]
    fn malformed_input_is_not_an_end_of_stream() {
        for line in [
            r#"{}"#,
            r#"{"prompt":" "}"#,
            r#"{"prompt":"a","prompt":"b"}"#,
            r#"{"prompt":"a","document_file":"x"}"#,
            r#"{"prompt":"a","response_format":"schema"}"#,
            r#"{"prompt":"a","response_format":"json_object","response_format":"json_object"}"#,
            r#"{"prompt":"\u0000"}"#,
            "\n",
        ] {
            assert!(read(&mut line.as_bytes(), false).is_err());
        }
        let mut huge = vec![b' '; MAX_LINE as usize + 8];
        huge.push(b'\n');
        let mut source = huge.as_slice();
        assert!(read(&mut source, false).is_err());
        assert_eq!(source.len(), 8);
    }
}
