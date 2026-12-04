//! Text segment order follows the pinned publisher's Qwen4 encoding protocol.

use candle::{bail, Error, Result};
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::collections::HashMap;
use std::fmt;

// Ordered objects preserve the publisher's tool-schema and argument order.
#[derive(Deserialize)]
#[serde(untagged)]
enum Json {
    Object(Object),
    Array(Vec<Json>),
    String(String),
    Bool(bool),
    Number(serde_json::Number),
    Null(()),
}

pub(super) struct Object(Vec<(String, Json)>);

impl<'de> Deserialize<'de> for Object {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct Ordered;
        impl<'de> Visitor<'de> for Ordered {
            type Value = Object;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an ordered JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Object, A::Error> {
                let mut entries = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, Json>()? {
                    if entries.iter().any(|(seen, _)| seen == &key) {
                        return Err(serde::de::Error::custom("duplicate tool key"));
                    }
                    entries.push((key, value));
                }
                Ok(Object(entries))
            }
        }
        deserializer.deserialize_map(Ordered)
    }
}

impl Object {
    fn get(&self, key: &str) -> Option<&Json> {
        self.0
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    pub(super) fn json(&self) -> Result<String> {
        let parts = self
            .0
            .iter()
            .map(|(key, value)| {
                Ok(format!(
                    "{}: {}",
                    serde_json::to_string(key).map_err(Error::wrap)?,
                    value.json()?
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(format!("{{{}}}", parts.join(", ")))
    }
}

impl Json {
    fn string(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text),
            _ => None,
        }
    }

    fn json(&self) -> Result<String> {
        match self {
            Self::Object(object) => object.json(),
            Self::Array(items) => Ok(format!(
                "[{}]",
                items
                    .iter()
                    .map(Json::json)
                    .collect::<Result<Vec<_>>>()?
                    .join(", ")
            )),
            Self::String(text) => serde_json::to_string(text).map_err(Error::wrap),
            Self::Bool(value) => Ok(value.to_string()),
            Self::Number(value) => Ok(value.to_string()),
            Self::Null(()) => Ok("null".to_owned()),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    messages: Vec<Message>,
    tools: Option<Vec<Object>>,
    #[serde(default = "enabled")]
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<Effort>,
    preserve_thinking: Option<bool>,
}

fn enabled() -> bool {
    true
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Effort {
    Xhigh,
    High,
    Low,
    Off,
}

impl Effort {
    fn text(self) -> &'static str {
        match self {
            Self::Xhigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

#[derive(Deserialize)]
struct Message {
    role: Role,
    content: Option<Content>,
    #[serde(alias = "reasoning")]
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<Object>>,
    #[serde(alias = "id")]
    tool_call_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Part {
    Text { text: String },
}

type Segments = Vec<(String, bool)>;

fn segment(output: &mut Segments, text: impl Into<String>, control: bool) {
    let text = text.into();
    if !text.is_empty() {
        output.push((text, control));
    }
}

fn content(message: &Message) -> Vec<&str> {
    match &message.content {
        None => Vec::new(),
        Some(Content::Text(text)) => vec![text],
        Some(Content::Parts(parts)) => parts
            .iter()
            .map(|Part::Text { text }| text.as_str())
            .collect(),
    }
}

fn tool_schema(output: &mut Segments, tools: &[Object]) -> Result<()> {
    if tools.is_empty() {
        return Ok(());
    }
    segment(output, "\n\n", true);
    segment(
        output,
        concat!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        ),
        true,
    );
    for tool in tools {
        let schema = match (
            tool.get("type").and_then(Json::string),
            tool.get("function"),
        ) {
            (Some("function"), Some(_)) => tool.json()?,
            (_, Some(value)) => format!(r#"{{"type": "function", "function": {}}}"#, value.json()?),
            _ => format!(r#"{{"type": "function", "function": {}}}"#, tool.json()?),
        };
        segment(output, schema, false);
        segment(output, "\n", true);
    }
    segment(
        output,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        true,
    );
    segment(output, "<tool_call>\n", true);
    segment(output, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", false);
    segment(output, "</tool_call>", true);
    Ok(())
}

fn tool_call(output: &mut Segments, call: &Object) -> Result<()> {
    let function = match call.get("function") {
        Some(Json::Object(function)) => function,
        _ => call,
    };
    let name = function
        .get("name")
        .and_then(Json::string)
        .unwrap_or_default();
    let parsed;
    let args = match function.get("arguments") {
        Some(Json::String(text)) if text.trim().is_empty() => None,
        Some(Json::String(text)) => {
            parsed = serde_json::from_str::<Json>(text).map_err(Error::wrap)?;
            Some(&parsed)
        }
        value => value,
    };
    let objects = match args {
        Some(Json::Object(object)) => vec![object],
        Some(Json::Array(items)) => items
            .iter()
            .map(|item| match item {
                Json::Object(object) => Ok(object),
                _ => Err(Error::Msg(
                    "qwen4 tokenizer: expected a tool argument object".into(),
                )),
            })
            .collect::<Result<Vec<_>>>()?,
        None | Some(Json::Null(())) => Vec::new(),
        _ => bail!("qwen4 tokenizer: unsupported tool arguments"),
    };
    let mut body = format!("<function={name}>\n");
    for object in objects {
        for (name, value) in &object.0 {
            let text = match value.string() {
                Some(text) => text.to_owned(),
                None => value.json()?,
            };
            body.push_str(&format!("<parameter={name}>\n{text}\n</parameter>\n"));
        }
    }
    body.push_str("</function>\n");
    segment(output, "<tool_call>\n", true);
    segment(output, body, false);
    segment(output, "</tool_call>", true);
    Ok(())
}

fn tool_order(messages: &[Message]) -> Vec<usize> {
    let mut order = Vec::with_capacity(messages.len());
    let mut calls = HashMap::new();
    let mut start = 0;
    while start < messages.len() {
        let message = &messages[start];
        if message.role == Role::Tool {
            let count = messages[start..]
                .iter()
                .take_while(|message| message.role == Role::Tool)
                .count();
            let end = start + count;
            let mut resolved = (start..end)
                .map(|index| {
                    messages[index]
                        .tool_call_id
                        .as_deref()
                        .and_then(|id| calls.get(id))
                        .map(|&position| (position, index))
                })
                .collect::<Option<Vec<_>>>();
            if let Some(ordering) = &mut resolved {
                ordering.sort_unstable();
                order.extend(ordering.iter().map(|&(_, index)| index));
            } else {
                order.extend(start..end);
            }
            start = end;
            continue;
        }
        if message.role == Role::Assistant {
            calls.clear();
            for (index, call) in message.tool_calls.iter().flatten().enumerate() {
                if let Some(id) = call.get("id").and_then(Json::string) {
                    calls.entry(id).or_insert(index);
                }
            }
        }
        order.push(start);
        start += 1;
    }
    order
}

pub(super) fn render(json: &str) -> Result<Segments> {
    let prompt: Prompt = serde_json::from_str(json).map_err(Error::wrap)?;
    if prompt.messages.is_empty() {
        bail!("qwen4 tokenizer: empty conversation")
    }
    let effort = prompt
        .reasoning_effort
        .unwrap_or(if prompt.enable_thinking == Some(false) {
            Effort::Off
        } else {
            Effort::High
        });
    if prompt
        .enable_thinking
        .is_some_and(|enabled| enabled == (effort == Effort::Off))
    {
        bail!("qwen4 tokenizer: conflicting thinking controls")
    }
    let mut output = Vec::new();
    segment(&mut output, "<|im_start|>system\n", true);
    segment(
        &mut output,
        format!("Reasoning effort is set to {}.", effort.text()),
        false,
    );
    tool_schema(&mut output, prompt.tools.as_deref().unwrap_or(&[]))?;
    segment(&mut output, "<|im_end|>\n", true);
    let last_user = prompt
        .messages
        .iter()
        .rposition(|message| message.role == Role::User);
    for index in tool_order(&prompt.messages) {
        let message = &prompt.messages[index];
        let mut pieces = content(message);
        let role = match message.role {
            Role::Developer | Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        segment(&mut output, format!("<|im_start|>{role}\n"), true);
        if message.role == Role::Assistant {
            let reasoning = if prompt.preserve_thinking == Some(false)
                && last_user.is_some_and(|last| index < last)
            {
                ""
            } else {
                message.reasoning_content.as_deref().unwrap_or("").trim()
            };
            segment(&mut output, "<think>", true);
            segment(&mut output, reasoning, false);
            segment(&mut output, "</think>", true);
            for piece in &mut pieces {
                *piece = piece.trim_start();
                if !piece.is_empty() {
                    break;
                }
            }
            for piece in pieces.iter_mut().rev() {
                *piece = piece.trim_end();
                if !piece.is_empty() {
                    break;
                }
            }
        }
        for piece in pieces {
            segment(&mut output, piece, false);
        }
        match message.role {
            Role::Assistant => {
                for call in message.tool_calls.iter().flatten() {
                    tool_call(&mut output, call)?;
                }
                segment(&mut output, "<|im_end|>", true);
                segment(&mut output, "\n", true);
            }
            Role::Tool => segment(&mut output, "\n<|im_end|>\n", true),
            _ => segment(&mut output, "<|im_end|>\n", true),
        }
    }
    if prompt.add_generation_prompt {
        segment(&mut output, "<|im_start|>assistant\n", true);
        segment(&mut output, "<think>", true);
        if effort == Effort::Off {
            segment(&mut output, "</think>", true);
        }
    }
    Ok(output)
}
