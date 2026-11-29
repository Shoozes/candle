use anyhow::{bail, ensure, Context, Result};
use minijinja::{context, value::from_args, Environment, Error, ErrorKind, Value};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;
use tokenizers::Tokenizer;

// Official Qwen/Qwen3.8-27B revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0.
const TOKENIZER_SHA: &str = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3";
const TEMPLATE_SHA: &str = "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375";
const IMAGE: u32 = 248056;
const VISION_START: u32 = 248053;
const VISION_END: u32 = 248054;

pub struct PromptAssets {
    pub tokenizer: Tokenizer,
    template: String,
    pub stop_tokens: [u32; 2],
}

fn read_pinned(path: &Path, size: u64, digest: &str) -> Result<Vec<u8>> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() == size,
        "unexpected size for {}",
        path.display()
    );
    let mut bytes = Vec::new();
    file.take(size + 1).read_to_end(&mut bytes)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == digest,
        "SHA-256 mismatch for {}",
        path.display()
    );
    Ok(bytes)
}

impl PromptAssets {
    pub fn load(dir: &Path) -> Result<Self> {
        let data = read_pinned(&dir.join("tokenizer.json"), 12_809_320, TOKENIZER_SHA)?;
        let tokenizer = Tokenizer::from_bytes(data).map_err(anyhow::Error::msg)?;
        let template = String::from_utf8(read_pinned(
            &dir.join("chat_template.jinja"),
            9_004,
            TEMPLATE_SHA,
        )?)?;
        for (token, id) in [
            ("<|vision_start|>", VISION_START),
            ("<|vision_end|>", VISION_END),
            ("<|image_pad|>", IMAGE),
            ("<|im_end|>", 248046),
            ("<|endoftext|>", 248044),
        ] {
            ensure!(
                tokenizer.token_to_id(token) == Some(id),
                "unexpected Qwen token ID for {token}"
            );
        }
        Ok(Self {
            tokenizer,
            template,
            stop_tokens: [248046, 248044],
        })
    }

    pub fn encode(&self, text: &str, image: bool) -> Result<Vec<u32>> {
        let encoded = self
            .tokenizer
            .encode(render(&self.template, text, image)?, false)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            !encoded.get_ids().is_empty(),
            "Qwen prompt produced no tokens"
        );
        Ok(encoded.get_ids().to_vec())
    }
}

fn render(template: &str, text: &str, image: bool) -> Result<String> {
    ensure!(!text.trim().is_empty(), "prompt is empty");
    ensure!(text.len() <= 16_384, "prompt exceeds 16 KiB");
    ensure!(
        !text.contains("<|") && !text.contains("<tool_response>"),
        "prompt contains reserved chat control syntax"
    );
    // Transformers' generation markers annotate assistant spans only. Preserve
    // their whitespace behavior when rendering the pinned template in MiniJinja.
    let template = template
        .replace("{%- generation %}", "{#- generation #}")
        .replace("{%- endgeneration %}", "{#- endgeneration #}");
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.add_function("raise_exception", |message: String| -> Result<(), Error> {
        Err(Error::new(ErrorKind::InvalidOperation, message))
    });
    env.set_unknown_method_callback(|_, value, method, args| {
        let Some(text) = value.as_str() else {
            return Err(Error::from(ErrorKind::UnknownMethod));
        };
        let (pattern,): (&str,) = from_args(args)?;
        match method {
            "startswith" => Ok(Value::from(text.starts_with(pattern))),
            "endswith" => Ok(Value::from(text.ends_with(pattern))),
            _ => Err(Error::from(ErrorKind::UnknownMethod)),
        }
    });
    env.add_template("qwen", &template)?;
    let content = if image {
        json!([{"type":"image"},{"type":"text","text":text}])
    } else {
        json!(text)
    };
    Ok(env.get_template("qwen")?.render(context!(
        messages => [json!({"role":"user","content":content})],
        add_generation_prompt => true,
        enable_thinking => false,
        add_vision_id => false,
    ))?)
}

pub fn split_image(ids: &[u32], image: bool) -> Result<(&[u32], &[u32])> {
    let mut markers = ids.iter().enumerate().filter_map(|(index, id)| {
        matches!(*id, IMAGE | VISION_START | VISION_END).then_some((index, *id))
    });
    if !image {
        ensure!(markers.next().is_none(), "vision tokens require one image");
        return Ok((ids, &[]));
    }
    match (
        markers.next(),
        markers.next(),
        markers.next(),
        markers.next(),
    ) {
        (Some((start, VISION_START)), Some((pad, IMAGE)), Some((end, VISION_END)), None)
            if start + 1 == pad && pad + 1 == end =>
        {
            let (prefix, suffix) = ids.split_at(pad);
            Ok((prefix, &suffix[1..]))
        }
        _ => bail!("expected one contiguous Qwen vision-start, image-pad and vision-end sequence"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_only_image_pad_and_rejects_malformed_spans() -> Result<()> {
        let ids = [1, VISION_START, IMAGE, VISION_END, 2];
        let (prefix, suffix) = split_image(&ids, true)?;
        assert_eq!(prefix, [1, VISION_START]);
        assert_eq!(suffix, [VISION_END, 2]);
        assert!(split_image(&ids, false).is_err());
        assert!(split_image(&[VISION_START, 7, IMAGE, VISION_END], true).is_err());
        assert!(split_image(&[VISION_START, IMAGE, VISION_END, IMAGE], true).is_err());
        assert!(split_image(&[1, 2], true).is_err());
        assert_eq!(split_image(&[1, 2], false)?.0, [1, 2]);
        Ok(())
    }
}
