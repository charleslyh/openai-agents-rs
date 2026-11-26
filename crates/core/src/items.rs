//! Run / model items in OpenAI Responses JSON shape (Python: `agents.items`).

use serde_json::{json, Value};

use crate::error::ModelError;
use crate::usage::Usage;

/// Responses API input item (`ResponseInputItemParam` as JSON).
pub type ResponseInputItem = Value;
/// Responses API output item (`ResponseOutputItem` as JSON).
pub type ResponseOutputItem = Value;

/// Provider-neutral model response (Python: `ModelResponse`).
#[derive(Debug, Clone)]
pub struct ModelResponse {
    /// Output items (messages, function calls, …).
    pub output: Vec<ResponseOutputItem>,
    /// Usage for this call.
    pub usage: Usage,
    /// Response id (Responses API).
    pub response_id: Option<String>,
    /// Transport request id when available.
    pub request_id: Option<String>,
    /// The provider's `usage` object exactly as received, kept only when
    /// `ModelSettings.preserve_raw_usage` is on (Python: `ModelResponse.raw_usage`). Useful for
    /// non-standard fields a gateway adds (cost, cache hits) that [`Usage`] does not model.
    pub raw_usage: Option<serde_json::Value>,
}

impl ModelResponse {
    /// Convert output items into input items for the next model turn.
    pub fn to_input_items(&self) -> Vec<ResponseInputItem> {
        self.output.clone()
    }
}

/// An item produced during a run (Python: `RunItem` union).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum RunItem {
    /// Assistant message.
    Message(MessageOutputItem),
    /// Tool / function call request from the model.
    ToolCall(ToolCallItem),
    /// Tool call result sent back to the model.
    ToolCallOutput(ToolCallOutputItem),
    /// Tool call paused for a resolution (not sent to the model as input).
    ToolInterruption(ToolInterruptionItem),
    /// A handoff request from one agent to another (Python: `HandoffCallItem`).
    HandoffCall(HandoffCallItem),
    /// The result of a handoff (Python: `HandoffOutputItem`).
    HandoffOutput(HandoffOutputItem),
    /// Model reasoning output (Python: `ReasoningItem`).
    Reasoning(ReasoningItem),
}

impl RunItem {
    /// Originating agent name.
    pub fn agent_name(&self) -> &str {
        match self {
            Self::Message(i) => &i.agent_name,
            Self::ToolCall(i) => &i.agent_name,
            Self::ToolCallOutput(i) => &i.agent_name,
            Self::ToolInterruption(i) => &i.agent_name,
            Self::HandoffCall(i) => &i.agent_name,
            Self::HandoffOutput(i) => &i.agent_name,
            Self::Reasoning(i) => &i.agent_name,
        }
    }

    /// Underlying Responses-format JSON.
    ///
    /// For [`Self::ToolInterruption`], returns the pending function_call raw item (not a model input).
    pub fn raw_item(&self) -> &Value {
        match self {
            Self::Message(i) => &i.raw_item,
            Self::ToolCall(i) => &i.raw_item,
            Self::ToolCallOutput(i) => &i.raw_item,
            Self::ToolInterruption(i) => &i.raw_item,
            Self::HandoffCall(i) => &i.raw_item,
            Self::HandoffOutput(i) => &i.raw_item,
            Self::Reasoning(i) => &i.raw_item,
        }
    }

    /// Whether this item may be forwarded as model input.
    ///
    /// Python forwards every run item except `ToolApprovalItem`, which is a placeholder for a
    /// call that has not been decided yet.
    pub fn is_model_input(&self) -> bool {
        !matches!(self, Self::ToolInterruption(_))
    }
}

/// A tool call that requests a handoff to another agent (Python: `HandoffCallItem`).
#[derive(Debug, Clone)]
pub struct HandoffCallItem {
    /// Agent that produced the item.
    pub agent_name: String,
    /// Raw function_call object addressed to the handoff tool.
    pub raw_item: ResponseOutputItem,
}

/// The result of a handoff (Python: `HandoffOutputItem`).
#[derive(Debug, Clone)]
pub struct HandoffOutputItem {
    /// Agent that produced the item (the source of the handoff).
    pub agent_name: String,
    /// Raw function_call_output object recording the transfer.
    pub raw_item: ResponseInputItem,
    /// Agent the run was handed off from.
    pub source_agent_name: String,
    /// Agent the run was handed off to.
    pub target_agent_name: String,
}

/// Model reasoning output (Python: `ReasoningItem`).
#[derive(Debug, Clone)]
pub struct ReasoningItem {
    /// Agent that produced the item.
    pub agent_name: String,
    /// Raw reasoning object.
    pub raw_item: ResponseOutputItem,
}

/// Message output item.
#[derive(Debug, Clone)]
pub struct MessageOutputItem {
    /// Agent that produced the item.
    pub agent_name: String,
    /// Raw Responses message object.
    pub raw_item: ResponseOutputItem,
}

/// Function/tool call item.
#[derive(Debug, Clone)]
pub struct ToolCallItem {
    /// Agent that produced the item.
    pub agent_name: String,
    /// Raw function_call object.
    pub raw_item: ResponseOutputItem,
}

/// Function/tool call output item.
#[derive(Debug, Clone)]
pub struct ToolCallOutputItem {
    /// Agent that produced the item.
    pub agent_name: String,
    /// Raw function_call_output object.
    pub raw_item: ResponseInputItem,
    /// Structured / string tool output.
    pub output: Value,
}

/// Tool call paused for a resolution (Python: `ToolApprovalItem`).
#[derive(Debug, Clone)]
pub struct ToolInterruptionItem {
    /// Agent that requested the tool call.
    pub agent_name: String,
    /// Tool name.
    pub tool_name: String,
    /// Model call id.
    pub call_id: String,
    /// Raw JSON arguments string.
    pub arguments: String,
    /// Underlying function_call object.
    pub raw_item: ResponseOutputItem,
}

impl ToolInterruptionItem {
    /// Convenience alias for tool name (Python: `ToolApprovalItem.name`; Python-only name, this crate has one type).
    pub fn name(&self) -> &str {
        &self.tool_name
    }
}

/// Helpers for building and inspecting items (Python: `ItemHelpers`).
pub struct ItemHelpers;

impl ItemHelpers {
    /// Normalize string or list input into a list of input items.
    pub fn input_to_new_input_list(input: &InputLike) -> Vec<ResponseInputItem> {
        match input {
            InputLike::Text(s) => vec![json!({"role": "user", "content": s})],
            InputLike::Items(items) => items.clone(),
        }
    }

    /// Extract concatenated assistant text from message run items.
    pub fn text_message_outputs(items: &[RunItem]) -> String {
        items
            .iter()
            .filter_map(|i| match i {
                RunItem::Message(m) => Some(Self::text_message_output(m)),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }

    /// Extract text from a single message item.
    pub fn text_message_output(message: &MessageOutputItem) -> String {
        extract_message_text(&message.raw_item).unwrap_or_default()
    }

    /// Build a standard assistant text message output item (test helper shape).
    pub fn text_message(content: impl Into<String>) -> ResponseOutputItem {
        let content = content.into();
        json!({
            "id": "1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "text": content,
                "annotations": [],
                "logprobs": []
            }]
        })
    }

    /// Build a function_call output item (test helper shape).
    pub fn function_tool_call(
        name: impl Into<String>,
        arguments: impl Into<String>,
        call_id: impl Into<String>,
    ) -> ResponseOutputItem {
        json!({
            "id": "1",
            "type": "function_call",
            "name": name.into(),
            "arguments": arguments.into(),
            "call_id": call_id.into()
        })
    }

    /// Build a function_call_output input item.
    pub fn function_call_output(
        call_id: impl Into<String>,
        output: impl Into<String>,
    ) -> ResponseInputItem {
        json!({
            "type": "function_call_output",
            "call_id": call_id.into(),
            "output": output.into()
        })
    }

    /// Build a user input item with multimodal content ([`ContentPart`]s): text, images, audio,
    /// files.
    ///
    /// By hand this is `json!({"role": "user", "content": [..]})` with one Responses-format part
    /// per entry; the Responses API forwards those parts almost unchanged, and the Chat
    /// Completions adapter translates each one. Pass the result to [`Runner::run`](crate::run::Runner::run)
    /// as is — one input item is a one-item input list — or collect several into a `Vec`.
    ///
    /// ```
    /// use opai_agents_core::items::{ContentPart, ItemHelpers};
    ///
    /// let message = ItemHelpers::user_message([
    ///     ContentPart::text("What is in this image?"),
    ///     ContentPart::image_url("https://example.com/cat.png"),
    /// ]);
    /// assert_eq!(message["role"], "user");
    /// ```
    pub fn user_message(parts: impl IntoIterator<Item = ContentPart>) -> ResponseInputItem {
        json!({
            "role": "user",
            "content": parts.into_iter().map(ContentPart::into_json).collect::<Vec<_>>(),
        })
    }
}

/// One part of a multimodal user message (Responses-format `input_text` / `input_image` /
/// `input_audio` / `input_file`).
///
/// The Responses API accepts this shape directly; the Chat Completions adapter translates each
/// variant (`crates/openai/src/chat_convert/to_chat.rs`). This only covers *input* parts: a tool
/// cannot hand an image or a file back to the model (D-044), and an assistant message's own
/// output parts (`output_text`, …) are untouched, provider-shaped JSON.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ContentPart {
    /// Plain text (`input_text`).
    Text(String),
    /// An image by URL (`input_image`), with an optional `detail` hint (`"auto"` if unset).
    ImageUrl {
        /// The image's URL (`http(s)://` or a `data:` URI).
        url: String,
        /// `"low"`, `"high"` or `"auto"`; the provider decides when unset.
        detail: Option<String>,
    },
    /// Inline audio (`input_audio`): base64 `data` and its `format` (e.g. `"wav"`, `"mp3"`).
    Audio {
        /// Base64-encoded audio bytes.
        data: String,
        /// The audio's encoding, e.g. `"wav"` or `"mp3"`.
        format: String,
    },
    /// A file (`input_file`), by inline base64 data or by an id the provider already has.
    File {
        /// Where the file's bytes come from.
        source: FileSource,
        /// Display name, when the provider wants one.
        filename: Option<String>,
    },
}

/// Where a [`ContentPart::File`]'s bytes come from.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum FileSource {
    /// Inline base64 file data.
    Data(String),
    /// A file id the provider already has (e.g. uploaded ahead of time).
    Id(String),
}

impl ContentPart {
    /// A text part.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// An image by URL, detail left to the provider. Chain [`Self::detail`] to set it.
    pub fn image_url(url: impl Into<String>) -> Self {
        Self::ImageUrl {
            url: url.into(),
            detail: None,
        }
    }

    /// Set the `detail` hint of an [`Self::ImageUrl`] part (`"low"` / `"high"` / `"auto"`). A
    /// no-op on any other variant.
    pub fn detail(mut self, detail: impl Into<String>) -> Self {
        if let Self::ImageUrl { detail: d, .. } = &mut self {
            *d = Some(detail.into());
        }
        self
    }

    /// Inline audio: base64 `data` and its `format` (e.g. `"wav"`, `"mp3"`).
    pub fn audio(data: impl Into<String>, format: impl Into<String>) -> Self {
        Self::Audio {
            data: data.into(),
            format: format.into(),
        }
    }

    /// A file by inline base64 `data`. Chain [`Self::filename`] to name it.
    pub fn file_data(data: impl Into<String>) -> Self {
        Self::File {
            source: FileSource::Data(data.into()),
            filename: None,
        }
    }

    /// A file by an id the provider already has. Chain [`Self::filename`] to name it.
    pub fn file_id(id: impl Into<String>) -> Self {
        Self::File {
            source: FileSource::Id(id.into()),
            filename: None,
        }
    }

    /// Set the display name of a [`Self::File`] part. A no-op on any other variant.
    pub fn filename(mut self, name: impl Into<String>) -> Self {
        if let Self::File { filename, .. } = &mut self {
            *filename = Some(name.into());
        }
        self
    }

    fn into_json(self) -> Value {
        match self {
            Self::Text(text) => json!({"type": "input_text", "text": text}),
            Self::ImageUrl { url, detail } => {
                let mut part = json!({"type": "input_image", "image_url": url});
                if let Some(detail) = detail {
                    part["detail"] = Value::String(detail);
                }
                part
            }
            Self::Audio { data, format } => json!({
                "type": "input_audio",
                "input_audio": {"data": data, "format": format},
            }),
            Self::File { source, filename } => {
                let mut part = match source {
                    FileSource::Data(data) => json!({"type": "input_file", "file_data": data}),
                    FileSource::Id(id) => json!({"type": "input_file", "file_id": id}),
                };
                if let Some(name) = filename {
                    part["filename"] = Value::String(name);
                }
                part
            }
        }
    }
}

/// Input accepted by `Runner::run` (string or Responses input list).
#[derive(Debug, Clone)]
pub enum InputLike {
    /// Plain user text.
    Text(String),
    /// Pre-built Responses input items.
    Items(Vec<ResponseInputItem>),
}

impl From<&str> for InputLike {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl From<String> for InputLike {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<Vec<ResponseInputItem>> for InputLike {
    fn from(value: Vec<ResponseInputItem>) -> Self {
        Self::Items(value)
    }
}

/// One input item is a one-item input list, so a builder like
/// [`ItemHelpers::user_message`] can be passed to `Runner::run` directly.
///
/// A bare JSON string is not an input item, so passing a [`Value::String`] here would be a
/// mistake: write the text as `&str` to mean a user message.
impl From<ResponseInputItem> for InputLike {
    fn from(value: ResponseInputItem) -> Self {
        Self::Items(vec![value])
    }
}

/// Extract assistant text from a message-shaped output item.
pub fn extract_message_text(item: &Value) -> Option<String> {
    if item.get("type").and_then(|t| t.as_str()) != Some("message") {
        return None;
    }
    let content = item.get("content")?.as_array()?;
    let mut out = String::new();
    for part in content {
        if part.get("type").and_then(|t| t.as_str()) == Some("output_text") {
            if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                out.push_str(text);
            }
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

#[cfg(test)]
mod multimodal_tests {
    use super::*;

    #[test]
    fn a_text_part_is_input_text() {
        let message = ItemHelpers::user_message([ContentPart::text("hi")]);
        assert_eq!(
            message,
            json!({"role": "user", "content": [{"type": "input_text", "text": "hi"}]})
        );
    }

    #[test]
    fn an_image_url_has_no_detail_field_unless_set() {
        let bare = ContentPart::image_url("https://x/y.png").into_json();
        assert_eq!(
            bare,
            json!({"type": "input_image", "image_url": "https://x/y.png"})
        );

        let detailed = ContentPart::image_url("https://x/y.png")
            .detail("high")
            .into_json();
        assert_eq!(
            detailed,
            json!({"type": "input_image", "image_url": "https://x/y.png", "detail": "high"})
        );
    }

    #[test]
    fn audio_carries_data_and_format() {
        let part = ContentPart::audio("YWJj", "wav").into_json();
        assert_eq!(
            part,
            json!({"type": "input_audio", "input_audio": {"data": "YWJj", "format": "wav"}})
        );
    }

    #[test]
    fn a_file_is_addressed_by_data_or_by_id_with_an_optional_name() {
        let by_data = ContentPart::file_data("YWJj")
            .filename("notes.txt")
            .into_json();
        assert_eq!(
            by_data,
            json!({"type": "input_file", "file_data": "YWJj", "filename": "notes.txt"})
        );

        let by_id = ContentPart::file_id("file_123").into_json();
        assert_eq!(by_id, json!({"type": "input_file", "file_id": "file_123"}));
    }

    #[test]
    fn a_user_message_mixes_several_parts_in_order() {
        let message = ItemHelpers::user_message([
            ContentPart::text("What is in this image?"),
            ContentPart::image_url("https://example.com/cat.png"),
        ]);
        assert_eq!(message["role"], "user");
        let content = message["content"].as_array().expect("content array");
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "input_text");
        assert_eq!(content[1]["type"], "input_image");
    }

    #[test]
    fn one_item_is_a_one_item_input_list() {
        let message = ItemHelpers::user_message([ContentPart::text("hi")]);
        let input: InputLike = message.clone().into();
        match input {
            InputLike::Items(items) => assert_eq!(items, vec![message]),
            InputLike::Text(text) => panic!("expected items, got text {text:?}"),
        }
    }
}

/// Concatenated refusal text of a message item, if it has any
/// (Python: `ItemHelpers.extract_refusal`).
pub fn extract_message_refusal(item: &Value) -> Option<String> {
    if item.get("type").and_then(|t| t.as_str()) != Some("message") {
        return None;
    }
    let refusal: String = item
        .get("content")?
        .as_array()?
        .iter()
        .filter(|part| part.get("type").and_then(|t| t.as_str()) == Some("refusal"))
        .filter_map(|part| part.get("refusal").and_then(|r| r.as_str()))
        .collect();
    (!refusal.is_empty()).then_some(refusal)
}

/// True if the item is a function_call.
pub fn is_function_call(item: &Value) -> bool {
    item.get("type").and_then(|t| t.as_str()) == Some("function_call")
}

/// True if the item is a reasoning output (Python: `ResponseReasoningItem`).
pub fn is_reasoning(item: &Value) -> bool {
    item.get("type").and_then(|t| t.as_str()) == Some("reasoning")
}

/// Parse function call fields.
///
/// Returns `(name, arguments, call_id)`. Unlike earlier releases this no longer invents a
/// placeholder `call_id`: a `function_call` without one is a malformed model response and
/// must surface as a model behavior error (Python raises `ModelBehaviorError`).
pub fn function_call_parts(item: &Value) -> Option<(String, String, String)> {
    if !is_function_call(item) {
        return None;
    }
    let name = item.get("name")?.as_str()?.to_string();
    let arguments = item
        .get("arguments")
        .and_then(|a| a.as_str())
        .unwrap_or("")
        .to_string();
    let call_id = item.get("call_id")?.as_str()?.to_string();
    if call_id.is_empty() {
        return None;
    }
    Some((name, arguments, call_id))
}

/// Parse function call fields, reporting malformed items as [`ModelError::Behavior`].
///
/// Python: a `ResponseFunctionToolCall` without a `call_id` fails validation (and shell /
/// apply_patch calls raise `ModelBehaviorError`), so the run aborts instead of silently
/// matching outputs against a fabricated id.
pub fn required_function_call_parts(item: &Value) -> Result<(String, String, String), ModelError> {
    if !is_function_call(item) {
        return Err(ModelError::Behavior(format!(
            "expected a function_call item, got {item}"
        )));
    }
    let Some(name) = item.get("name").and_then(|n| n.as_str()) else {
        return Err(ModelError::Behavior(
            "function_call item is missing `name`".into(),
        ));
    };
    let Some(call_id) = item.get("call_id").and_then(|c| c.as_str()) else {
        return Err(ModelError::Behavior(format!(
            "Function call `{name}` is missing call_id."
        )));
    };
    if call_id.is_empty() {
        return Err(ModelError::Behavior(format!(
            "Function call `{name}` is missing call_id."
        )));
    }
    let arguments = item
        .get("arguments")
        .and_then(|a| a.as_str())
        .unwrap_or("")
        .to_string();
    Ok((name.to_string(), arguments, call_id.to_string()))
}

/// Whether reasoning item ids are kept when run items become model input
/// (Python: `ReasoningItemIdPolicy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningItemIdPolicy {
    /// Keep the ids as the provider returned them (default).
    #[default]
    Preserve,
    /// Strip the `id` of reasoning items from input the runner builds.
    Omit,
}

/// Convert an output item to input, applying `policy` (Python: `run_item_to_input_item`).
///
/// Only `reasoning` items change: their `id` is removed under [`ReasoningItemIdPolicy::Omit`].
pub(crate) fn apply_reasoning_item_id_policy(
    item: &serde_json::Value,
    policy: Option<ReasoningItemIdPolicy>,
) -> serde_json::Value {
    if policy != Some(ReasoningItemIdPolicy::Omit)
        || item.get("type").and_then(serde_json::Value::as_str) != Some("reasoning")
    {
        return item.clone();
    }
    let mut item = item.clone();
    if let Some(map) = item.as_object_mut() {
        map.remove("id");
    }
    item
}
