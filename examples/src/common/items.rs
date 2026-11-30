//! Reading Responses-format JSON: what an item is, and what text it carries.
//!
//! This module decodes, it does not print. Every function here returns plain data — a `String`, a
//! `(call_id, output)` pair — so a caller can use it to *report* a value (`format!`) or to *write*
//! it through [`super::print`] without pulling the printer into its signature. `print` renders
//! what this module interprets, and never interprets on its own.
//!
//! The items come from three places that all speak the same shape: a request's `input_items`, a
//! response's `output`, and the items a session stored. Keeping one reader for all three is what
//! stops a live response and a completed run from disagreeing about the same item.

use opai_agents::RunItem;
use serde_json::Value;

/// Role of an item: the `role` of a message, otherwise its `type` (`reasoning`, `function_call`),
/// and `?` when it has neither.
pub(crate) fn role(item: &Value) -> &str {
    item["role"]
        .as_str()
        .or_else(|| item["type"].as_str())
        .unwrap_or("?")
}

/// Text carried by a stored or completed item.
///
/// Responses reasoning items keep it in `summary`, Chat Completions ones in `content`; either
/// field may be a plain string or an array of `{"text": ..}` parts. Both [`stored`] and
/// [`reasoning_text`] use this, so a reasoning item is never dropped because of its shape.
pub(crate) fn text(value: &Value) -> String {
    let mut pieces = Vec::new();
    for key in ["content", "summary"] {
        let text = match &value[key] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|part| part["text"].as_str())
                .collect::<Vec<_>>()
                .join(""),
            _ => String::new(),
        };
        if !text.is_empty() {
            pieces.push(text);
        }
    }
    pieces.join("\n")
}

/// The `(role, text)` of a stored item, for a caller that lists the history.
pub(crate) fn stored(value: &Value) -> (String, String) {
    (role(value).to_string(), text(value))
}

/// Text of a completed reasoning item, whatever shape the provider used to store it.
pub(crate) fn reasoning_text(item: &RunItem) -> String {
    text(item.raw_item())
}

/// Text of a message item and nothing else. Unlike [`text`], a reasoning item yields nothing, so a
/// caller that prints reasoning separately does not print it twice.
pub(crate) fn message_text(item: &Value) -> String {
    if item["type"] == "message" {
        text(item)
    } else {
        String::new()
    }
}

/// `(name, arguments, call_id)` of one tool call: the JSON of a `function_call` item.
pub(crate) fn tool_call_parts(value: &Value) -> (String, String, String) {
    let name = value["name"].as_str().unwrap_or("tool").to_string();
    let arguments = value["arguments"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| value["arguments"].to_string());
    (name, arguments, call_id(value))
}

/// `(name, call_id)` of one tool result. A result usually carries only the `call_id`, so the name
/// is a fallback for a caller that prints it before its request was seen.
pub(crate) fn tool_output_parts(value: &Value) -> (String, String) {
    let name = value["name"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| "tool".to_string());
    (name, call_id(value))
}

/// The `call_id` of a tool call or result, falling back to the item `id`.
fn call_id(value: &Value) -> String {
    value["call_id"]
        .as_str()
        .or_else(|| value["id"].as_str())
        .unwrap_or("?")
        .to_string()
}

/// The output of a tool result as text: a plain string without its JSON quotes, anything else as
/// compact JSON.
pub(crate) fn tool_output_text(value: &Value) -> String {
    match &value["output"] {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// `(call_id, name, arguments)` of every tool call in a response's output.
pub(crate) fn tool_calls(output: &[Value]) -> Vec<(String, String, String)> {
    output
        .iter()
        .filter(|item| item["type"] == "function_call")
        .map(|item| {
            let (name, arguments, call_id) = tool_call_parts(item);
            (call_id, name, arguments)
        })
        .collect()
}

/// `(call_id, output)` of every tool result among these items, usually a request's input.
pub(crate) fn tool_outputs(items: &[Value]) -> Vec<(String, String)> {
    items
        .iter()
        .filter(|item| item["type"] == "function_call_output")
        .map(|item| (call_id(item), tool_output_text(item)))
        .collect()
}

/// One `[role] text` line per item, for a caller that wants the conversation as plain text.
pub(crate) fn lines(items: &[Value]) -> String {
    items
        .iter()
        .map(|item| format!("[{}] {}", role(item), text(item)))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use opai_agents::ReasoningItem;
    use serde_json::json;

    use super::*;

    #[test]
    fn a_message_and_a_reasoning_item_both_expose_their_text() {
        let message = json!({"type": "message", "role": "assistant", "content": [{"text": "hi"}]});
        assert_eq!(role(&message), "assistant");
        assert_eq!(message_text(&message), "hi");

        let reasoning = json!({"type": "reasoning", "summary": [{"text": "plan"}]});
        assert_eq!(role(&reasoning), "reasoning");
        // A reasoning item never leaks into `message_text`: its caller prints it separately.
        assert_eq!(message_text(&reasoning), "");
        assert_eq!(text(&reasoning), "plan");
    }

    #[test]
    fn stored_items_keep_the_type_as_the_role() {
        let (role, text) = stored(&json!({
            "type": "reasoning",
            "content": [{"text": "chat thought", "type": "reasoning_text"}],
            "summary": []
        }));
        assert_eq!(role, "reasoning");
        assert_eq!(text, "chat thought");
    }

    #[test]
    fn reasoning_text_reads_both_provider_shapes() {
        let summary = RunItem::Reasoning(ReasoningItem {
            agent_name: "A".into(),
            raw_item: json!({"type": "reasoning", "summary": [{"text": "plan"}]}),
        });
        let content = RunItem::Reasoning(ReasoningItem {
            agent_name: "A".into(),
            raw_item: json!({
                "type": "reasoning",
                "content": [{"text": "think", "type": "reasoning_text"}]
            }),
        });
        assert_eq!(reasoning_text(&summary), "plan");
        assert_eq!(reasoning_text(&content), "think");
    }

    #[test]
    fn a_string_output_loses_its_json_quotes_and_a_call_is_found_by_its_id() {
        let call =
            json!({"type": "function_call", "name": "lookup", "arguments": "{}", "call_id": "c1"});
        assert_eq!(
            tool_call_parts(&call),
            ("lookup".into(), "{}".into(), "c1".into())
        );

        let result = json!({"type": "function_call_output", "call_id": "c1", "output": "shipped"});
        assert_eq!(tool_output_parts(&result), ("tool".into(), "c1".into()));
        assert_eq!(tool_output_text(&result), "shipped");
        assert_eq!(
            tool_outputs(&[result]),
            vec![("c1".to_string(), "shipped".to_string())]
        );
    }

    #[test]
    fn lines_keep_the_role_of_every_item() {
        let items = [
            json!({"role": "user", "content": "hi"}),
            json!({"type": "reasoning", "summary": [{"text": "plan"}]}),
        ];
        assert_eq!(lines(&items), "[user] hi\n[reasoning] plan");
    }
}
