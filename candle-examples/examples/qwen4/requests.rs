//! Bounded local requests. Each record supplies its complete prompt. Only
//! an explicitly enabled token prefix can be reused across records.
use anyhow::{ensure, Context, Result};
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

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

pub(super) fn read(reader: &mut dyn BufRead) -> Result<Option<Request>> {
    let mut buf = Vec::new();
    if reader.take(MAX_LINE + 1).read_until(b'\n', &mut buf)? == 0 {
        return Ok(None);
    }
    ensure!(
        buf.len() as u64 <= MAX_LINE,
        "JSONL record exceeds {MAX_LINE} bytes"
    );
    let request: Request =
        serde_json::from_slice(&buf).context("expected one JSONL prompt and optional document")?;
    ensure!(
        !request.prompt.trim().is_empty() && !request.prompt.contains('\0'),
        "expected a nonempty prompt without NUL bytes"
    );
    Ok(Some(request))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_independent_records_and_eof() -> Result<()> {
        let mut bytes =
            &b"{\"prompt\":\"one\",\"document\":\"first\\n\\nsecond\"}\r\n{\"prompt\":\"two\"}"[..];
        let one = read(&mut bytes)?.unwrap();
        assert_eq!(one.prompt, "one");
        assert_eq!(one.document.as_deref(), Some("first\n\nsecond"));
        let two = read(&mut bytes)?.unwrap();
        assert_eq!(two.prompt, "two");
        assert!(two.document.is_none());
        assert!(one.response_format.is_none() && two.response_format.is_none());
        assert!(read(&mut bytes)?.is_none());
        Ok(())
    }

    #[test]
    fn json_object_is_an_explicit_per_record_opt_in() -> Result<()> {
        let mut bytes =
            &b"{\"prompt\":\"one\",\"response_format\":\"json_object\"}\n{\"prompt\":\"two\"}"[..];
        assert_eq!(
            read(&mut bytes)?.unwrap().response_format,
            Some(ResponseFormat::JsonObject)
        );
        assert!(read(&mut bytes)?.unwrap().response_format.is_none());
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
            assert!(read(&mut line.as_bytes()).is_err());
        }
        let mut huge = vec![b' '; MAX_LINE as usize + 8];
        huge.push(b'\n');
        let mut source = huge.as_slice();
        assert!(read(&mut source).is_err());
        assert_eq!(source.len(), 8);
    }
}
