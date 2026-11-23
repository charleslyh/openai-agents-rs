//! Unified terminal output for the examples.
//!
//! Every example prints the same shape of transcript:
//!
//! ```text
//! [user]
//!     This is what user input
//! [agent(Assistant)]
//!     [1][reasoning]
//!         This is reasoning content
//!     [1][toolcall][request] get_weather-call_1
//!         { "city": "Tokyo" }
//!     [1][toolcall][result] get_weather-call_1
//!         "sunny"
//!     [1][text]
//!         This is the formal agent message output
//! ```
//!
//! Labels are colored when stdout is a terminal (`NO_COLOR` disables, `FORCE_COLOR` enables),
//! reasoning content is dimmed, and JSON payloads are pretty-printed with matching indentation.
//! [`Printer`] is the stateful form used for streaming; the free functions cover one-shot prints
//! from places that do not own a printer (tool functions, simple `Runner::run` examples). Free
//! functions use a `print_` prefix; `Printer` methods keep the short names.

use std::io::{self, IsTerminal, Write};

use opai_agents::{ItemHelpers, RunItem, RunResult};
use serde_json::Value;

const INDENT: &str = "    ";
const BODY_INDENT: &str = "        ";

#[derive(Clone, Copy)]
struct Palette {
    role: &'static str,
    reasoning: &'static str,
    text: &'static str,
    request: &'static str,
    result: &'static str,
    note: &'static str,
    dim: &'static str,
    reset: &'static str,
}

const PLAIN: Palette = Palette {
    role: "",
    reasoning: "",
    text: "",
    request: "",
    result: "",
    note: "",
    dim: "",
    reset: "",
};

const ANSI: Palette = Palette {
    role: "\x1b[1;36m",
    reasoning: "\x1b[2m",
    text: "\x1b[1;34m",
    request: "\x1b[1;32m",
    result: "\x1b[1;33m",
    note: "\x1b[1;35m",
    dim: "\x1b[2m",
    reset: "\x1b[0m",
};

fn palette() -> Palette {
    if std::env::var_os("NO_COLOR").is_some() {
        return PLAIN;
    }
    if std::env::var("FORCE_COLOR").is_ok_and(|v| v != "0") {
        return ANSI;
    }
    if io::stdout().is_terminal() {
        ANSI
    } else {
        PLAIN
    }
}

/// Payload of a tool call or a tool result. Strings that hold JSON are pretty-printed too.
pub enum Payload<'a> {
    Text(&'a str),
    Json(&'a Value),
}

impl<'a> From<&'a str> for Payload<'a> {
    fn from(value: &'a str) -> Self {
        Self::Text(value)
    }
}

impl<'a> From<&'a String> for Payload<'a> {
    fn from(value: &'a String) -> Self {
        Self::Text(value)
    }
}

impl<'a> From<&'a Value> for Payload<'a> {
    fn from(value: &'a Value) -> Self {
        Self::Json(value)
    }
}

fn render(payload: Payload<'_>, pretty: bool) -> String {
    let raw = match payload {
        Payload::Json(value) => {
            if pretty {
                serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
            } else {
                value.to_string()
            }
        }
        Payload::Text(text) => {
            if pretty {
                match serde_json::from_str::<Value>(text) {
                    Ok(value) => {
                        serde_json::to_string_pretty(&value).unwrap_or_else(|_| text.to_string())
                    }
                    Err(_) => text.to_string(),
                }
            } else {
                text.to_string()
            }
        }
    };
    let mut indented = String::new();
    for line in raw.lines() {
        indented.push_str(BODY_INDENT);
        indented.push_str(line);
        indented.push('\n');
    }
    indented
}

/// A section whose content arrives incrementally.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Reasoning,
    Text,
}

/// Stateful writer for one agent's transcript in one run.
pub struct Printer<W: Write> {
    out: W,
    agent: String,
    agent_printed: bool,
    turn: usize,
    pretty: bool,
    palette: Palette,
    section: Option<Section>,
}

impl Printer<io::Stdout> {
    /// Print to stdout, starting at turn 1.
    pub fn new(agent: impl Into<String>) -> Self {
        Self::to(io::stdout(), agent)
    }
}

impl<W: Write> Printer<W> {
    /// Print to any writer (useful for tests).
    pub fn to(out: W, agent: impl Into<String>) -> Self {
        Self {
            out,
            agent: agent.into(),
            agent_printed: false,
            turn: 1,
            pretty: true,
            palette: palette(),
            section: None,
        }
    }

    /// Disable ANSI colors regardless of the terminal.
    pub fn without_color(&mut self) {
        self.palette = PLAIN;
    }

    /// Whether JSON payloads get multi-line indentation (on by default).
    pub fn pretty(&mut self, enabled: bool) {
        self.pretty = enabled;
    }

    /// Current turn number.
    pub fn turn(&self) -> usize {
        self.turn
    }

    /// Start the next model turn.
    pub fn next_turn(&mut self) {
        self.turn += 1;
    }

    /// Print a user input block (not part of a turn).
    pub fn user(&mut self, text: &str) -> io::Result<()> {
        self.close_section()?;
        self.role("user", self.palette.role)?;
        self.body(text)
    }

    /// Print (once per agent) the header that contains the following turn blocks.
    pub fn agent(&mut self, name: &str) -> io::Result<()> {
        self.close_section()?;
        if name.is_empty() {
            self.agent_printed = true;
            return Ok(());
        }
        if !self.agent_printed || self.agent != name {
            self.role(&format!("agent({name})"), self.palette.role)?;
            self.agent = name.to_string();
            self.agent_printed = true;
        }
        Ok(())
    }

    /// Print a reasoning block in dim text.
    pub fn reasoning(&mut self, text: &str) -> io::Result<()> {
        self.block(Section::Reasoning, text)
    }

    /// Print a formal agent message block.
    pub fn text(&mut self, text: &str) -> io::Result<()> {
        self.block(Section::Text, text)
    }

    /// Print a tool-call request block. `call_id` is optional for tools that print locally.
    pub fn tool_request<'a>(
        &mut self,
        name: &str,
        call_id: Option<&str>,
        arguments: impl Into<Payload<'a>>,
    ) -> io::Result<()> {
        self.close_section()?;
        self.ensure_agent()?;
        let label = match call_id {
            Some(id) => format!("[{}][toolcall][request] {name}-{id}", self.turn),
            None => format!("[{}][toolcall][request] {name}", self.turn),
        };
        self.marker(&label, self.palette.request)?;
        self.out
            .write_all(render(arguments.into(), self.pretty).as_bytes())
    }

    /// Print a tool-call result block.
    pub fn tool_result<'a>(
        &mut self,
        name: &str,
        call_id: Option<&str>,
        output: impl Into<Payload<'a>>,
    ) -> io::Result<()> {
        self.close_section()?;
        self.ensure_agent()?;
        let label = match call_id {
            Some(id) => format!("[{}][toolcall][result] {name}-{id}", self.turn),
            None => format!("[{}][toolcall][result] {name}", self.turn),
        };
        self.marker(&label, self.palette.result)?;
        self.out
            .write_all(render(output.into(), self.pretty).as_bytes())
    }

    /// Print a short status line that is not part of the model transcript.
    pub fn note(&mut self, text: &str) -> io::Result<()> {
        self.close_section()?;
        self.role("note", self.palette.note)?;
        self.body(text)
    }

    /// Open a streaming block for deltas. Calling it again with the same section is a no-op.
    pub fn open(&mut self, section: Section) -> io::Result<()> {
        if self.section == Some(section) {
            return Ok(());
        }
        self.close_section()?;
        self.ensure_agent()?;
        let (label, color) = match section {
            Section::Reasoning => ("reasoning", self.palette.reasoning),
            Section::Text => ("text", self.palette.text),
        };
        self.marker(&format!("[{}][{label}]", self.turn), color)?;
        self.out.write_all(BODY_INDENT.as_bytes())?;
        if section == Section::Reasoning {
            self.out.write_all(self.palette.dim.as_bytes())?;
        }
        self.section = Some(section);
        self.out.flush()
    }

    /// Write one streamed delta, opening its block on the first call.
    pub fn delta(&mut self, section: Section, text: &str) -> io::Result<()> {
        self.open(section)?;
        self.out.write_all(text.as_bytes())?;
        self.out.flush()
    }

    /// Close the open streaming block. Call it once the stream ends.
    pub fn finish(&mut self) -> io::Result<()> {
        self.close_section()
    }

    fn block(&mut self, section: Section, text: &str) -> io::Result<()> {
        self.close_section()?;
        self.ensure_agent()?;
        let (label, color) = match section {
            Section::Reasoning => ("reasoning", self.palette.reasoning),
            Section::Text => ("text", self.palette.text),
        };
        self.marker(&format!("[{}][{label}]", self.turn), color)?;
        if section == Section::Reasoning {
            writeln!(
                self.out,
                "{BODY_INDENT}{}{text}{}",
                self.palette.dim, self.palette.reset
            )?;
        } else {
            self.body(text)?;
        }
        Ok(())
    }

    fn ensure_agent(&mut self) -> io::Result<()> {
        if self.agent_printed {
            Ok(())
        } else {
            let name = self.agent.clone();
            self.agent(&name)
        }
    }

    fn role(&mut self, label: &str, color: &str) -> io::Result<()> {
        writeln!(self.out, "{color}[{label}]{}", self.palette.reset)
    }

    fn marker(&mut self, label: &str, color: &str) -> io::Result<()> {
        writeln!(self.out, "{INDENT}{color}{label}{}", self.palette.reset)
    }

    fn body(&mut self, text: &str) -> io::Result<()> {
        for line in text.lines() {
            writeln!(self.out, "{BODY_INDENT}{line}")?;
        }
        Ok(())
    }

    fn close_section(&mut self) -> io::Result<()> {
        if let Some(section) = self.section.take() {
            if section == Section::Reasoning {
                self.out.write_all(self.palette.reset.as_bytes())?;
            }
            writeln!(self.out)?;
            self.out.flush()?;
        }
        Ok(())
    }
}

/// Print one user input block.
pub fn print_user(text: &str) {
    let _ = Printer::new("").user(text);
}

/// Print the agent's final answer as one text block.
pub fn print_final_output(agent: &str, output: &str) {
    let _ = Printer::new(agent).text(output);
}

/// Print a short status line.
pub fn print_note(text: &str) {
    let _ = Printer::new("").note(text);
}

/// Print a tool-call request from a place that has no printer (e.g. a tool function).
pub fn print_tool_request<'a>(
    name: &str,
    call_id: Option<&str>,
    arguments: impl Into<Payload<'a>>,
) {
    let _ = Printer::new("").tool_request(name, call_id, arguments);
}

/// Print a tool-call result from a place that has no printer (e.g. a tool function).
pub fn print_tool_result<'a>(name: &str, call_id: Option<&str>, output: impl Into<Payload<'a>>) {
    let _ = Printer::new("").tool_result(name, call_id, output);
}

/// Print a completed run: user input, agent header and every transcript item in order.
pub fn print_transcript(agent: &str, input: &str, result: &RunResult) {
    let mut printer = Printer::new(agent);
    let printed = write_transcript(&mut printer, input, result);
    if let Err(error) = printed {
        print_note(&format!("could not format the transcript: {error}"));
    }
}

fn write_transcript<W: Write>(
    printer: &mut Printer<W>,
    input: &str,
    result: &RunResult,
) -> io::Result<()> {
    printer.user(input)?;
    let mut saw_tool = false;
    for item in &result.new_items {
        match item {
            RunItem::Reasoning(_) => {
                let text = reasoning_text(item);
                if !text.is_empty() {
                    printer.reasoning(&text)?;
                }
            }
            RunItem::ToolCall(call) => {
                let (name, arguments, call_id) = tool_call_parts(&call.raw_item);
                printer.tool_request(&name, Some(&call_id), &arguments)?;
                saw_tool = true;
            }
            RunItem::ToolCallOutput(output) => {
                let (name, call_id) = tool_output_parts(&output.raw_item);
                printer.tool_result(&name, Some(&call_id), &output.output)?;
            }
            RunItem::Message(message) => {
                if saw_tool {
                    printer.next_turn();
                    saw_tool = false;
                }
                let text = ItemHelpers::text_message_output(message);
                if !text.is_empty() {
                    printer.text(&text)?;
                }
            }
            RunItem::HandoffOutput(handoff) if !handoff.target_agent_name.is_empty() => {
                printer.agent(&handoff.target_agent_name)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn reasoning_text(item: &RunItem) -> String {
    let value = item.raw_item();
    value["summary"]
        .as_array()
        .map(|parts| {
            parts
                .iter()
                .filter_map(|part| part["text"].as_str())
                .collect::<Vec<_>>()
                .join("")
        })
        .filter(|text| !text.is_empty())
        .or_else(|| value["content"].as_str().map(str::to_string))
        .unwrap_or_default()
}

fn tool_call_parts(value: &Value) -> (String, String, String) {
    let name = value["name"].as_str().unwrap_or("tool").to_string();
    let arguments = value["arguments"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| value["arguments"].to_string());
    let call_id = value["call_id"]
        .as_str()
        .or_else(|| value["id"].as_str())
        .unwrap_or("?")
        .to_string();
    (name, arguments, call_id)
}

fn tool_output_parts(value: &Value) -> (String, String) {
    let call_id = value["call_id"]
        .as_str()
        .or_else(|| value["id"].as_str())
        .unwrap_or("?")
        .to_string();
    let name = value["name"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| "tool".to_string());
    (name, call_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn printed(agent: &str, action: impl FnOnce(&mut Printer<Vec<u8>>)) -> String {
        let mut printer = Printer::to(Vec::new(), agent);
        printer.without_color();
        action(&mut printer);
        String::from_utf8(printer.out).unwrap()
    }

    #[test]
    fn transcript_blocks_use_the_shared_layout() {
        let output = printed("Assistant", |p| {
            p.user("Hello").unwrap();
            p.reasoning("thinking").unwrap();
            p.tool_request("weather", Some("call_1"), r#"{"city":"Tokyo"}"#)
                .unwrap();
            p.tool_result("weather", Some("call_1"), r#"{"temp":18}"#)
                .unwrap();
            p.text("It is 18C").unwrap();
        });
        assert_eq!(
            output,
            concat!(
                "[user]\n",
                "        Hello\n",
                "[agent(Assistant)]\n",
                "    [1][reasoning]\n",
                "        thinking\n",
                "    [1][toolcall][request] weather-call_1\n",
                "        {\n",
                "          \"city\": \"Tokyo\"\n",
                "        }\n",
                "    [1][toolcall][result] weather-call_1\n",
                "        {\n",
                "          \"temp\": 18\n",
                "        }\n",
                "    [1][text]\n",
                "        It is 18C\n",
            )
        );
    }

    #[test]
    fn streaming_deltas_share_one_block_and_next_turn_changes_the_index() {
        let output = printed("Thinker", |p| {
            p.delta(Section::Reasoning, "hm").unwrap();
            p.delta(Section::Reasoning, " ok").unwrap();
            p.delta(Section::Text, "answer").unwrap();
            p.next_turn();
            p.text("next turn").unwrap();
        });
        assert!(output.contains("[1][reasoning]\n        hm ok\n"));
        assert!(output.contains("    [1][text]\n        answer\n"));
        assert!(output.contains("    [2][text]\n        next turn\n"));
    }

    #[test]
    fn pretty_can_be_turned_off() {
        let output = printed("A", |p| {
            p.pretty(false);
            p.tool_request("echo", None, r#"{"x":1}"#).unwrap();
        });
        assert_eq!(
            output,
            "[agent(A)]\n    [1][toolcall][request] echo\n        {\"x\":1}\n"
        );
    }
}
