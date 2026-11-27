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
//!     [1][tool][get_weather][call_1] request
//!         { "city": "Tokyo" }
//!     [1][tool][get_weather][call_1] respond
//!         "sunny"
//!     [1][text]
//!         This is the formal agent message output
//! ```
//!
//! Labels are colored when stdout is a terminal (`NO_COLOR` disables, `FORCE_COLOR` enables),
//! reasoning content is dimmed, and JSON payloads are pretty-printed with matching indentation.
//! Consecutive deltas of the same kind share one block. Tool calls are queued until the tool phase
//! ends, then printed as adjacent `request` markers followed by adjacent `respond` markers, each
//! written as `[index][tool][name][id] request/respond`. A response usually carries only the
//! `call_id`, so the printer remembers `call_id -> name` from the requests and resolves it.
//! Every colored `[label]` -- `[user]`, `[agent(name)]`, `[note]`, `[stored]`, `[compacting]`,
//! `[final output]` -- goes through one shared writer parameterised by [`RoleStyle`]: a transcript
//! keeps the text on indented lines below its header, a status tag puts it inline or in that same
//! indented block, and a stored-history snapshot aligns and folds it into a single trimmed line
//! with ellipsis markers. `[note]` is just one label for plain status lines, not a wrapper around
//! the others. Long lines wrap at `COLUMNS` (120 by default) with a matching continuation indent,
//! so terminal wrapping cannot push the text back to column zero;
//! [`Printer::wrap_width`] overrides it.
//!
//! [`Printer`] is the stateful form used for streaming; the free functions in `print`
//! cover one-shot prints from places that do not own a printer (tool functions, simple
//! `Runner::run` examples). Examples import the module as `use common::print;`, so both use
//! short names: `print::note(..)` matches `Printer::note(..)`.

use std::collections::HashMap;
use std::io::{self, IsTerminal, Write};
use std::sync::Arc;

use opai_agents::{ItemHelpers, OutputOrigin, RunEnd, RunItem, RunResult, Session};
use serde_json::Value;

const INDENT: &str = "    ";
const BODY_INDENT: &str = "        ";

/// Wrap at the terminal width reported by `COLUMNS`; 120 is a safe fallback for pipes and CI.
fn terminal_width() -> usize {
    std::env::var("COLUMNS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|width| *width >= 20)
        .unwrap_or(120)
}

/// Layout of one `[user]` / `[agent(name)]` block.
///
/// Every role header and its text are written through one shared path, so a live transcript and
/// a stored-history snapshot differ only in these options. The default is the transcript layout:
/// the header on its own line, the full text on indented lines below it.
#[derive(Clone, Copy)]
pub struct RoleStyle {
    /// Prefix before the header and before every body or continuation line.
    pub indent: &'static str,
    /// Keep the text on the header line instead of starting a new body line.
    pub inline: bool,
    /// Column at which inline text starts; `0` means one space after the header. Pass the widest
    /// header of a group to line up all of their contents.
    pub content_column: usize,
    /// Fold the text into one line and trim it with `ellipsis` markers.
    pub one_line: bool,
    /// Max visible characters of the folded text; `0` derives it from the wrap width.
    pub max_width: usize,
    /// Marker inserted at every folded line break and at the trim point.
    pub ellipsis: &'static str,
}

impl Default for RoleStyle {
    fn default() -> Self {
        Self {
            indent: "",
            inline: false,
            content_column: 0,
            one_line: false,
            max_width: 0,
            ellipsis: "...",
        }
    }
}

/// Fold text into one line. Each folded break leaves an ellipsis, and an over-long result is
/// trimmed with another one, so a long stored message stays on one line while still marking
/// every place where content was dropped.
fn one_line_text(text: &str, style: &RoleStyle, available: usize) -> String {
    let mut folded = String::new();
    for (index, line) in text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .enumerate()
    {
        if index > 0 {
            folded.push_str(style.ellipsis);
        }
        folded.push_str(line);
    }
    let budget = if style.max_width > 0 {
        style.max_width
    } else {
        available
    };
    if budget == 0 || folded.chars().count() <= budget {
        return folded;
    }
    let keep = budget.saturating_sub(style.ellipsis.chars().count());
    let head: String = folded.chars().take(keep).collect();
    format!("{head}{}", style.ellipsis)
}

#[derive(Clone, Copy)]
struct Palette {
    role: &'static str,
    reasoning: &'static str,
    text: &'static str,
    request: &'static str,
    respond: &'static str,
    note: &'static str,
    dim: &'static str,
    reset: &'static str,
}

const PLAIN: Palette = Palette {
    role: "",
    reasoning: "",
    text: "",
    request: "",
    respond: "",
    note: "",
    dim: "",
    reset: "",
};

const ANSI: Palette = Palette {
    role: "\x1b[1;36m",
    reasoning: "\x1b[2m",
    text: "\x1b[1;34m",
    request: "\x1b[1;32m",
    respond: "\x1b[1;33m",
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

/// Payload of a tool request or a tool response. JSON objects and arrays are pretty-printed;
/// plain strings are printed as text without JSON quotes.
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
    match payload {
        Payload::Json(value) => {
            // A tool returning a plain string should read as text, not as a JSON string literal
            // wrapped in quotes.
            if let Some(text) = value.as_str() {
                return text.to_string();
            }
            if pretty {
                serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
            } else {
                value.to_string()
            }
        }
        Payload::Text(text) => {
            if pretty {
                match serde_json::from_str::<Value>(text) {
                    Ok(Value::String(unquoted)) => unquoted,
                    Ok(value) => {
                        serde_json::to_string_pretty(&value).unwrap_or_else(|_| text.to_string())
                    }
                    Err(_) => text.to_string(),
                }
            } else {
                text.to_string()
            }
        }
    }
}

/// A section whose content arrives incrementally.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Reasoning,
    Text,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ToolKind {
    Request,
    Respond,
}

impl ToolKind {
    fn status(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Respond => "respond",
        }
    }
}

#[derive(Clone)]
struct ToolEntry {
    kind: ToolKind,
    name: String,
    call_id: Option<String>,
    payload: String,
}

/// Stateful writer for one agent's transcript in one run.
pub(crate) struct Printer<W: Write> {
    out: W,
    agent: String,
    agent_printed: bool,
    turn: usize,
    pretty: bool,
    palette: Palette,
    section: Option<Section>,
    width: usize,
    column: usize,
    /// Continuation indent for wrapped lines; owned so a `RoleStyle` can compose its own prefix.
    indent: String,
    /// Tool-call entries wait here until the tool phase ends, so request markers stay together
    /// and respond markers stay together.
    pending_tools: Vec<ToolEntry>,
    /// Tool-call outputs usually carry only a `call_id`, not the tool name. Remember the name
    /// from the request so the response marker can look it up.
    tool_names: HashMap<String, String>,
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
            width: terminal_width(),
            column: 0,
            indent: BODY_INDENT.to_string(),
            pending_tools: Vec::new(),
            tool_names: HashMap::new(),
        }
    }

    /// Disable ANSI colors regardless of the terminal.
    pub fn without_color(&mut self) {
        self.palette = PLAIN;
    }

    /// Enable ANSI colors regardless of the terminal (mainly for tests).
    pub fn with_color(&mut self) {
        self.palette = ANSI;
    }

    /// Return the underlying writer (useful for inspecting output in tests).
    pub fn into_inner(self) -> W {
        self.out
    }

    /// Whether JSON payloads get multi-line indentation (on by default).
    pub fn pretty(&mut self, enabled: bool) {
        self.pretty = enabled;
    }

    /// Set the column at which long lines wrap with a matching continuation indent.
    pub fn wrap_width(&mut self, width: usize) {
        self.width = width.max(20);
    }

    /// Current turn number.
    pub fn turn(&self) -> usize {
        self.turn
    }

    /// Start the next model turn, after flushing any tool calls of the current one.
    pub fn next_turn(&mut self) -> io::Result<()> {
        self.flush_tools()?;
        self.turn += 1;
        Ok(())
    }

    /// Print a user input block (not part of a turn).
    pub fn user(&mut self, text: &str) -> io::Result<()> {
        write_user(self, text)
    }

    /// Print a user input block with a custom layout.
    pub fn user_styled(&mut self, text: &str, style: &RoleStyle) -> io::Result<()> {
        write_user_styled(self, text, style)
    }

    /// Print one `[label]` block (header + text) with a custom layout.
    pub fn role_styled(&mut self, label: &str, text: &str, style: &RoleStyle) -> io::Result<()> {
        write_role(self, label, text, style)
    }

    /// Print (once per agent) the header that contains the following turn blocks.
    ///
    /// Calling it with the current name is a no-op, so a stream can announce its agent before
    /// every delta without breaking up an open reasoning or text block. A different name is a
    /// handoff: it gets its own header.
    pub fn agent(&mut self, name: &str) -> io::Result<()> {
        write_agent(self, name)
    }

    /// Print a bare `[agent]` header, once, for a run whose agent name is not known.
    ///
    /// A model sees its input and output but not the name of the agent that owns it, so a
    /// narrating model without a name announces the agent anonymously.
    pub fn unnamed_agent(&mut self) -> io::Result<()> {
        write_unnamed_agent(self)
    }

    /// Begin a new run on the same writer: turn 1, no agent header yet, no remembered tool calls.
    pub fn restart(&mut self, agent: impl Into<String>) -> io::Result<()> {
        self.flush_tools()?;
        self.agent = agent.into();
        self.agent_printed = false;
        self.turn = 1;
        self.tool_names.clear();
        Ok(())
    }

    /// Print a reasoning block in dim text.
    pub fn reasoning(&mut self, text: &str) -> io::Result<()> {
        write_reasoning(self, text)
    }

    /// Print a formal agent message block.
    pub fn text(&mut self, text: &str) -> io::Result<()> {
        write_text(self, text)
    }

    /// Queue a tool-call request. It is written with the other requests when the tool phase ends.
    /// `call_id` is optional for tools that print locally.
    pub fn tool_request<'a>(
        &mut self,
        name: &str,
        call_id: Option<&str>,
        arguments: impl Into<Payload<'a>>,
    ) -> io::Result<()> {
        write_tool_request(self, name, call_id, arguments)
    }

    /// Queue a tool-call response. It is written with the other responses when the tool phase ends.
    /// The name is looked up from the request's `call_id`; the argument is only a fallback for
    /// responses whose request was not printed through this printer.
    pub fn tool_respond<'a>(
        &mut self,
        name: &str,
        call_id: Option<&str>,
        output: impl Into<Payload<'a>>,
    ) -> io::Result<()> {
        write_tool_respond(self, name, call_id, output)
    }

    /// Print a plain status line under the `[note]` label.
    ///
    /// A single line shares the header, with its text at the 8-space body column; multi-line
    /// notes keep the indented block.
    pub fn note(&mut self, text: &str) -> io::Result<()> {
        write_note(self, text)
    }

    /// Print the usage of the current turn as `[n][usage] text`, in the tool marker layout.
    pub fn usage(&mut self, text: &str) -> io::Result<()> {
        write_usage(self, text)
    }

    /// Print a request body about to be sent to the model as `[n][request]` followed by its
    /// pretty-printed JSON, in the same marker layout as a queued tool call.
    pub fn request_body(&mut self, body: &Value) -> io::Result<()> {
        write_request_body(self, body)
    }

    /// Print one colored `[label]` and its text on the same line, e.g. `[stored] 4 stored items`.
    ///
    /// The same shared writer as `[user]`, `[agent(name)]` and `[note]`, so a status label stands
    /// on its own instead of being wrapped in a redundant `[note]` prefix.
    pub fn tag(&mut self, label: &str, text: &str) -> io::Result<()> {
        write_tag(self, label, text)
    }

    /// Print a colored `[label]` header and the full text in the indented `[user]`-style block.
    ///
    /// Nothing is trimmed or cut: every line of the text keeps its own indented line, and long
    /// lines wrap instead of being shortened. Use it for content worth reading in full.
    pub fn tag_block(&mut self, label: &str, text: &str) -> io::Result<()> {
        write_tag_block(self, label, text)
    }

    /// Write a colored `[label]` and account for its visible width. Shared by every label --
    /// role blocks, notes and status tags; ANSI escapes stay outside `write_wrapped`, so they
    /// never count as columns.
    fn write_tag(&mut self, label: &str, color: &str) -> io::Result<()> {
        write!(self.out, "{color}[{label}]{}", self.palette.reset)?;
        self.column += label.chars().count() + 2;
        Ok(())
    }

    /// The single writer behind `user`, `agent`, `note`, status tags and stored-history snapshots.
    ///
    /// `text: None` prints only the header (an agent header has no text of its own). `style`
    /// decides the prefix, whether the text shares the header line, which column it starts at,
    /// and whether it is folded into one trimmed line.
    fn role_block(
        &mut self,
        label: &str,
        color: &str,
        text: Option<&str>,
        style: &RoleStyle,
    ) -> io::Result<()> {
        self.close_section()?;
        self.indent = style.indent.to_string();
        self.column = style.indent.len();
        self.out.write_all(style.indent.as_bytes())?;
        self.write_tag(label, color)?;
        let header_column = self.column;
        match text {
            None => {
                writeln!(self.out)?;
                self.column = 0;
            }
            Some(text) if style.inline => {
                let column = style.content_column.max(header_column + 1);
                for _ in header_column..column {
                    self.out.write_all(b" ")?;
                }
                self.column = column;
                self.indent = " ".repeat(column);
                let available = self.width.saturating_sub(1).max(10).saturating_sub(column);
                let rendered = if style.one_line {
                    one_line_text(text, style, available)
                } else {
                    text.to_string()
                };
                self.write_wrapped(&rendered)?;
                writeln!(self.out)?;
                self.column = 0;
            }
            Some(text) => {
                writeln!(self.out)?;
                self.column = 0;
                let body_indent = format!("{}{}", style.indent, BODY_INDENT);
                if style.one_line {
                    let available = self
                        .width
                        .saturating_sub(1)
                        .max(10)
                        .saturating_sub(body_indent.len());
                    self.write_line(&one_line_text(text, style, available), &body_indent)?;
                } else {
                    for line in text.lines() {
                        self.write_line(line, &body_indent)?;
                    }
                }
            }
        }
        self.out.flush()
    }

    /// Open a streaming block for deltas. Calling it again with the same section is a no-op.
    pub fn open(&mut self, section: Section) -> io::Result<()> {
        if self.section == Some(section) {
            return Ok(());
        }
        self.flush_tools()?;
        let (label, color) = match section {
            Section::Reasoning => ("reasoning", self.palette.reasoning),
            Section::Text => ("text", self.palette.text),
        };
        self.marker(&format!("[{}][{label}]", self.turn), color)?;
        self.out.write_all(BODY_INDENT.as_bytes())?;
        self.indent = BODY_INDENT.to_string();
        self.column = BODY_INDENT.len();
        if section == Section::Reasoning {
            self.out.write_all(self.palette.dim.as_bytes())?;
        }
        self.section = Some(section);
        self.out.flush()
    }

    /// Write one streamed delta, opening its block on the first call.
    pub fn delta(&mut self, section: Section, text: &str) -> io::Result<()> {
        self.open(section)?;
        self.write_wrapped(text)?;
        self.out.flush()
    }

    /// Close the open streaming block and flush queued tool calls. Call it once the stream ends.
    pub fn finish(&mut self) -> io::Result<()> {
        self.flush_tools()
    }

    fn block(&mut self, section: Section, text: &str) -> io::Result<()> {
        self.open(section)?;
        self.write_wrapped(text)?;
        self.close_section()
    }

    fn write_agent(&mut self) -> io::Result<()> {
        if self.agent.is_empty() {
            return Ok(());
        }
        if !self.agent_printed {
            let label = format!("agent({})", self.agent);
            self.role_block(&label, self.palette.role, None, &RoleStyle::default())?;
            self.agent_printed = true;
        }
        Ok(())
    }

    /// Write queued tool calls as one block per kind. `close_section` is deliberately not called
    /// by the queue methods: a delta block stays open until the next different section arrives.
    fn flush_tools(&mut self) -> io::Result<()> {
        self.close_section()?;
        self.write_agent()?;
        if self.pending_tools.is_empty() {
            return Ok(());
        }
        for kind in [ToolKind::Request, ToolKind::Respond] {
            let group: Vec<ToolEntry> = self
                .pending_tools
                .iter()
                .filter(|entry| entry.kind == kind)
                .cloned()
                .collect();
            if group.is_empty() {
                continue;
            }
            let color = match kind {
                ToolKind::Request => self.palette.request,
                ToolKind::Respond => self.palette.respond,
            };
            for entry in group {
                let id = entry
                    .call_id
                    .as_deref()
                    .map(|id| format!("[{id}]"))
                    .unwrap_or_default();
                self.marker(
                    &format!(
                        "[{}][tool][{}]{} {}",
                        self.turn,
                        entry.name,
                        id,
                        kind.status()
                    ),
                    color,
                )?;
                for line in entry.payload.lines() {
                    self.write_line(line, BODY_INDENT)?;
                }
            }
        }
        self.pending_tools.clear();
        self.out.flush()
    }

    fn marker(&mut self, label: &str, color: &str) -> io::Result<()> {
        writeln!(self.out, "{INDENT}{color}{label}{}", self.palette.reset)?;
        self.column = 0;
        Ok(())
    }

    /// Write one logical line, wrapping long content with the same indent on continuation lines.
    fn write_line(&mut self, text: &str, indent: &str) -> io::Result<()> {
        self.out.write_all(indent.as_bytes())?;
        self.indent = indent.to_string();
        self.column = indent.len();
        self.write_wrapped(text)?;
        writeln!(self.out)
    }

    /// Write text one character at a time, inserting an indented continuation before the
    /// terminal would wrap. ANSI colour codes carry no width and are written outside this path.
    fn write_wrapped(&mut self, text: &str) -> io::Result<()> {
        let limit = self.width.saturating_sub(1).max(10);
        for ch in text.chars() {
            if ch == '\n' {
                self.wrap_newline()?;
                continue;
            }
            if self.column >= limit {
                self.wrap_newline()?;
            }
            let mut buffer = [0; 4];
            self.out.write_all(ch.encode_utf8(&mut buffer).as_bytes())?;
            self.column += 1;
        }
        Ok(())
    }

    fn wrap_newline(&mut self) -> io::Result<()> {
        self.out.write_all(b"\n")?;
        self.out.write_all(self.indent.as_bytes())?;
        self.column = self.indent.len();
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
        self.column = 0;
        Ok(())
    }
}

// Atomic writers: every piece of transcript text is produced here, and `Printer`'s methods only
// track state and delegate. Keeping the layout in one layer means the state machine (turn number,
// agent header, queued tool markers, open section) never has to know how a label or a block looks.

/// A user input block (not part of a turn).
pub(crate) fn write_user<W: Write>(printer: &mut Printer<W>, text: &str) -> io::Result<()> {
    write_user_styled(printer, text, &RoleStyle::default())
}

/// A user input block with a custom layout.
pub(crate) fn write_user_styled<W: Write>(
    printer: &mut Printer<W>,
    text: &str,
    style: &RoleStyle,
) -> io::Result<()> {
    write_role(printer, "user", text, style)
}

/// One `[label]` block (header + text) with a custom layout.
pub(crate) fn write_role<W: Write>(
    printer: &mut Printer<W>,
    label: &str,
    text: &str,
    style: &RoleStyle,
) -> io::Result<()> {
    printer.role_block(label, printer.palette.role, Some(text), style)
}

/// The agent header, once per agent and again after a handoff.
pub(crate) fn write_agent<W: Write>(printer: &mut Printer<W>, name: &str) -> io::Result<()> {
    if name.is_empty() {
        printer.agent_printed = true;
        return Ok(());
    }
    if printer.agent_printed && printer.agent == name {
        return Ok(());
    }
    printer.flush_tools()?;
    if printer.agent != name {
        printer.agent = name.to_string();
        printer.agent_printed = false;
    }
    printer.write_agent()
}

/// A bare `[agent]` header for a run whose agent name is unknown.
pub(crate) fn write_unnamed_agent<W: Write>(printer: &mut Printer<W>) -> io::Result<()> {
    if printer.agent_printed {
        return Ok(());
    }
    printer.flush_tools()?;
    printer.role_block("agent", printer.palette.role, None, &RoleStyle::default())?;
    printer.agent_printed = true;
    Ok(())
}

/// A reasoning block in dim text.
pub(crate) fn write_reasoning<W: Write>(printer: &mut Printer<W>, text: &str) -> io::Result<()> {
    printer.block(Section::Reasoning, text)
}

/// A formal agent message block.
pub(crate) fn write_text<W: Write>(printer: &mut Printer<W>, text: &str) -> io::Result<()> {
    printer.block(Section::Text, text)
}

/// Queue a tool-call request; the tool phase writes it with the other requests.
pub(crate) fn write_tool_request<'a, W: Write, P: Into<Payload<'a>>>(
    printer: &mut Printer<W>,
    name: &str,
    call_id: Option<&str>,
    arguments: P,
) -> io::Result<()> {
    if let Some(call_id) = call_id {
        printer
            .tool_names
            .insert(call_id.to_string(), name.to_string());
    }
    printer.pending_tools.push(ToolEntry {
        kind: ToolKind::Request,
        name: name.to_string(),
        call_id: call_id.map(str::to_string),
        payload: render(arguments.into(), printer.pretty),
    });
    Ok(())
}

/// Queue a tool-call response; the tool phase writes it with the other responses.
pub(crate) fn write_tool_respond<'a, W: Write, P: Into<Payload<'a>>>(
    printer: &mut Printer<W>,
    name: &str,
    call_id: Option<&str>,
    output: P,
) -> io::Result<()> {
    let resolved = call_id.and_then(|id| printer.tool_names.get(id).cloned());
    printer.pending_tools.push(ToolEntry {
        kind: ToolKind::Respond,
        name: resolved.unwrap_or_else(|| name.to_string()),
        call_id: call_id.map(str::to_string),
        payload: render(output.into(), printer.pretty),
    });
    Ok(())
}

/// A plain `[note]` line, inline when it is one line.
pub(crate) fn write_note<W: Write>(printer: &mut Printer<W>, text: &str) -> io::Result<()> {
    let style = if text.lines().count() == 1 {
        RoleStyle {
            inline: true,
            content_column: BODY_INDENT.len(),
            ..Default::default()
        }
    } else {
        RoleStyle::default()
    };
    printer.role_block("note", printer.palette.note, Some(text), &style)
}

/// `[n][usage] text` in the tool-marker layout.
pub(crate) fn write_usage<W: Write>(printer: &mut Printer<W>, text: &str) -> io::Result<()> {
    printer.flush_tools()?;
    let color = printer.palette.note;
    let label = format!("[{}][usage] {text}", printer.turn);
    printer.marker(&label, color)
}

/// `[n][request]` followed by the pretty-printed JSON body, in the tool-marker layout.
pub(crate) fn write_request_body<W: Write>(
    printer: &mut Printer<W>,
    body: &Value,
) -> io::Result<()> {
    printer.flush_tools()?;
    let label = format!("[{}][request]", printer.turn);
    printer.marker(&label, printer.palette.note)?;
    let text = serde_json::to_string_pretty(body).unwrap_or_else(|_| body.to_string());
    for line in text.lines() {
        printer.write_line(line, BODY_INDENT)?;
    }
    printer.out.flush()
}

/// One `[label] text` line.
pub(crate) fn write_tag<W: Write>(
    printer: &mut Printer<W>,
    label: &str,
    text: &str,
) -> io::Result<()> {
    let style = RoleStyle {
        inline: true,
        ..Default::default()
    };
    printer.role_block(label, printer.palette.note, Some(text), &style)
}

/// A `[label]` header with the full text in the indented block.
pub(crate) fn write_tag_block<W: Write>(
    printer: &mut Printer<W>,
    label: &str,
    text: &str,
) -> io::Result<()> {
    printer.role_block(
        label,
        printer.palette.note,
        Some(text),
        &RoleStyle::default(),
    )
}

/// Print one user input block.
pub fn user(text: &str) {
    let _ = Printer::new("").user(text);
}

/// Print a short status line under the plain `[note]` label.
pub fn note(text: &str) {
    let _ = Printer::new("").note(text);
}

/// Print one colored status tag and its text, e.g. `[compacting] #1: 4 older items`.
pub fn tag(label: &str, text: &str) {
    let _ = Printer::new("").tag(label, text);
}

/// Print a colored tag header and the full text in the indented `[user]`-style block.
pub fn tag_block(label: &str, text: &str) {
    let _ = Printer::new("").tag_block(label, text);
}

/// Print a tool-call request from a place that has no printer (e.g. a tool function).
pub fn tool_request<'a>(name: &str, call_id: Option<&str>, arguments: impl Into<Payload<'a>>) {
    let mut printer = Printer::new("");
    let _ = printer.tool_request(name, call_id, arguments);
    let _ = printer.finish();
}

/// Print a tool-call response from a place that has no printer (e.g. a tool function).
pub fn tool_respond<'a>(name: &str, call_id: Option<&str>, output: impl Into<Payload<'a>>) {
    let mut printer = Printer::new("");
    let _ = printer.tool_respond(name, call_id, output);
    let _ = printer.finish();
}

/// Print the readable part of a session's stored history through the shared `[user]` /
/// `[agent(name)]` blocks.
///
/// This reads stored history (possibly across many runs) rather than the new items of one run.
/// The blocks are indented under one `[label]` status line, their text starts at one aligned
/// column, and long messages are folded into one trimmed line. Reasoning
/// items are printed too: their text usually lives in `summary` rather than `content`. The label
/// reports both the number of lines shown and the number of items actually stored, in case an
/// item (e.g. a tool call) carries no text at all.
pub async fn history(
    session: &Arc<dyn Session>,
    label: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let items = session.get_items(None).await?;
    let entries = history_entries(&items);
    let summary = history_summary(entries.len(), items.len());
    let widest = entries
        .iter()
        .map(|(header, _)| header.chars().count())
        .max()
        .unwrap_or(0);
    // indent + "[" + widest label + "]" + one separating space
    let style = RoleStyle {
        indent: BODY_INDENT,
        inline: true,
        content_column: BODY_INDENT.len() + widest + 3,
        one_line: true,
        ..Default::default()
    };
    let mut printer = Printer::new("");
    printer.tag(label, &summary)?;
    for (header, text) in &entries {
        printer.role_styled(header, text, &style)?;
    }
    Ok(())
}

/// Turn stored items into printable `(header, text)` pairs.
///
/// Reasoning items carry their text in `summary`, so they are included rather than dropped;
/// only items with no text at all (e.g. a tool call) cannot produce a line.
fn history_entries(items: &[Value]) -> Vec<(String, String)> {
    items
        .iter()
        .filter_map(|item| {
            let (role, text) = stored_item_text(item);
            (!text.is_empty()).then(|| (history_header(&role), text))
        })
        .collect()
}

/// Stored `assistant` messages use the same header (and the same agent name) as a live block.
fn history_header(role: &str) -> String {
    if role == "assistant" {
        format!("agent({})", super::SESSION_AGENT_NAME)
    } else {
        role.to_string()
    }
}

/// Count only the lines that are actually printed, while keeping the skipped items visible.
fn history_summary(shown: usize, stored: usize) -> String {
    if shown == stored {
        format!("{stored} stored items")
    } else {
        format!("{shown} shown of {stored} stored items")
    }
}

/// Text carried by a stored or completed item.
///
/// Responses reasoning items keep it in `summary`, Chat Completions ones in `content`; either
/// field may be a plain string or an array of `{"text": ..}` parts. Both `stored_item_text` and
/// `reasoning_text` use this, so a reasoning item is never dropped because of its shape.
pub(crate) fn item_text(value: &Value) -> String {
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

fn stored_item_text(item: &Value) -> (String, String) {
    let role = item["role"]
        .as_str()
        .or_else(|| item["type"].as_str())
        .unwrap_or("?")
        .to_string();
    (role, item_text(item))
}

/// Print a completed run's items, then its final output when the items do not already show it.
///
/// Use it after [`user`] has echoed the input, so the question is visible while the model is
/// working. The agent header is derived from the run itself. Reasoning, tool calls and the model's
/// messages come from `new_items`; a `[final output]` block is added only when
/// `RunResult::summary()` says the final value is not what those items show, so a plain answer is
/// never printed twice.
pub fn run_items(result: &RunResult) {
    let mut printer = Printer::new(agent_name_for_result(result));
    if let Err(error) = write_run_items(&mut printer, result) {
        note(&format!("could not format the transcript: {error}"));
    }
}

fn agent_name_for_result(result: &RunResult) -> &str {
    result
        .new_items
        .iter()
        .map(|item| item.agent_name())
        .find(|name| !name.is_empty())
        .unwrap_or(result.last_agent_name.as_str())
}

/// Print every item of a completed run through the shared writer, then the final output when the
/// items do not already show it.
///
/// [`run_items`] owns a printer and calls this; helpers that hold their own printer can call it
/// directly. Either way reasoning, tool calls and the answer come from one path, so a caller never
/// drops reasoning by printing only the final answer.
fn write_run_items<W: Write>(printer: &mut Printer<W>, result: &RunResult) -> io::Result<()> {
    write_items(printer, &result.new_items)?;
    if let Some(value) = final_output_not_in_items(result) {
        write_final_output_block(printer, &value)?;
    }
    Ok(())
}

/// The `[final output]` block: the value that the run actually returned to its caller.
fn write_final_output_block<W: Write>(printer: &mut Printer<W>, value: &Value) -> io::Result<()> {
    printer.tag_block("final output", &final_output_text(value))
}

/// The final value when the printed items do not show it, otherwise `None`.
///
/// `RunResult::summary()` is the same view a streamed run receives as its last event. A plain text
/// answer from a model message was already printed by `write_items`. The other cases are facts
/// only the summary knows: an output guardrail rewrote the value (the message keeps the model's
/// text), tool results became the answer without a message, or the value is structured (the
/// message carries compact JSON). Interrupted and cancelled runs have no final output to show.
fn final_output_not_in_items(result: &RunResult) -> Option<Value> {
    match result.summary().end {
        RunEnd::Completed(output)
            if final_output_differs(
                output.rewritten_by.as_deref(),
                &output.origin,
                &output.value,
            ) =>
        {
            Some(output.value)
        }
        _ => None,
    }
}

/// The three facts the summary states, kept separate so the condition is testable without a
/// `RunResult`: a rewrite leaves the model's text in the items, a tool-result answer has no
/// message item, and a structured value was printed by the model as compact JSON.
fn final_output_differs(rewritten_by: Option<&str>, origin: &OutputOrigin, value: &Value) -> bool {
    rewritten_by.is_some()
        || !matches!(origin, OutputOrigin::Message)
        || !matches!(value, Value::String(_) | Value::Null)
}

/// Text form of a final output: plain text as-is, structured values as pretty JSON, `null` empty.
fn final_output_text(value: &Value) -> String {
    match value.as_str() {
        Some(text) => text.to_string(),
        None => structured_output_text(value),
    }
}

fn structured_output_text(value: &Value) -> String {
    if value.is_null() {
        return String::new();
    }
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

fn write_items<W: Write>(printer: &mut Printer<W>, items: &[RunItem]) -> io::Result<()> {
    let mut saw_tool = false;
    for item in items {
        // A tool phase ends as soon as the next model output arrives. Reasoning comes before the
        // final message, so advancing only on Message left the second reasoning under turn 1.
        if saw_tool && matches!(item, RunItem::Reasoning(_) | RunItem::Message(_)) {
            printer.next_turn()?;
            saw_tool = false;
        }
        match item {
            RunItem::Reasoning(_) => write_reasoning_item(printer, item)?,
            RunItem::ToolCall(call) => {
                let (name, arguments, call_id) = tool_call_parts(&call.raw_item);
                printer.tool_request(&name, Some(&call_id), &arguments)?;
                saw_tool = true;
            }
            RunItem::ToolCallOutput(output) => {
                let (name, call_id) = tool_output_parts(&output.raw_item);
                printer.tool_respond(&name, Some(&call_id), &output.output)?;
            }
            RunItem::Message(message) => {
                let text = ItemHelpers::text_message_output(message);
                if !text.is_empty() {
                    printer.text(&text)?;
                }
            }
            RunItem::HandoffCall(call) => {
                let (name, arguments, call_id) = tool_call_parts(&call.raw_item);
                printer.tool_request(&name, Some(&call_id), &arguments)?;
                saw_tool = true;
            }
            RunItem::HandoffOutput(handoff) => {
                let (_, call_id) = tool_output_parts(&handoff.raw_item);
                printer.tool_respond("handoff", Some(&call_id), &handoff.raw_item["output"])?;
                if !handoff.target_agent_name.is_empty() {
                    printer.agent(&handoff.target_agent_name)?;
                }
            }
            _ => {}
        }
    }
    printer.finish()
}

/// Text of a completed reasoning item, whatever shape the provider used to store it.
pub(crate) fn reasoning_text(item: &RunItem) -> String {
    item_text(item.raw_item())
}

/// Print one item's reasoning text, if it is a reasoning item with content.
fn write_reasoning_item<W: Write>(printer: &mut Printer<W>, item: &RunItem) -> io::Result<()> {
    if let RunItem::Reasoning(_) = item {
        let text = reasoning_text(item);
        if !text.is_empty() {
            printer.reasoning(&text)?;
        }
    }
    Ok(())
}

pub(crate) fn tool_call_parts(value: &Value) -> (String, String, String) {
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
    use opai_agents::{
        HandoffCallItem, HandoffOutputItem, MessageOutputItem, ReasoningItem, ToolCallItem,
        ToolCallOutputItem,
    };
    use serde_json::json;

    use super::*;

    fn printed(agent: &str, action: impl FnOnce(&mut Printer<Vec<u8>>)) -> String {
        let mut printer = Printer::to(Vec::new(), agent);
        printer.without_color();
        printer.wrap_width(80);
        action(&mut printer);
        printer.finish().unwrap();
        String::from_utf8(printer.out).unwrap()
    }

    #[test]
    fn switching_agents_prints_the_new_header_and_repeating_a_name_does_not() {
        let output = printed("", |p| {
            p.agent("Triage").unwrap();
            p.agent("Triage").unwrap();
            p.text("handing over").unwrap();
            p.agent("Billing").unwrap();
            p.text("you owe 10").unwrap();
        });
        assert_eq!(output.matches("[agent(Triage)]").count(), 1, "{output}");
        assert_eq!(output.matches("[agent(Billing)]").count(), 1, "{output}");
        assert!(
            output.find("handing over").unwrap() < output.find("[agent(Billing)]").unwrap(),
            "{output}"
        );
    }

    #[test]
    fn tag_block_keeps_the_full_text_in_a_user_style_block() {
        let output = printed("", |p| {
            p.tag_block(
                "compacted",
                "Goal: keep this\nDone: and this is much longer than the line",
            )
            .unwrap();
        });
        assert!(
            output.starts_with("[compacted]\n        Goal: keep this\n"),
            "{output}"
        );
        assert!(
            output.contains("        Done: and this is much longer than the line\n"),
            "{output}"
        );
        assert_eq!(output.lines().count(), 3, "{output}");
        assert!(!output.contains("..."), "{output}");
    }

    #[test]
    fn transcript_blocks_use_the_shared_layout() {
        let output = printed("Assistant", |p| {
            p.user("Hello").unwrap();
            p.reasoning("thinking").unwrap();
            p.tool_request("weather", Some("call_1"), r#"{"city":"Tokyo"}"#)
                .unwrap();
            p.tool_respond("weather", Some("call_1"), r#"{"temp":18}"#)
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
                "    [1][tool][weather][call_1] request\n",
                "        {\n",
                "          \"city\": \"Tokyo\"\n",
                "        }\n",
                "    [1][tool][weather][call_1] respond\n",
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
            p.next_turn().unwrap();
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
            concat!(
                "[agent(A)]\n",
                "    [1][tool][echo] request\n",
                "        {\"x\":1}\n",
            )
        );
    }

    #[test]
    fn repeated_agent_keeps_reasoning_open_and_tool_markers_stay_grouped() {
        let output = printed("A", |p| {
            p.pretty(false);
            p.agent("A").unwrap();
            p.delta(Section::Reasoning, "a").unwrap();
            p.agent("A").unwrap();
            p.delta(Section::Reasoning, " b").unwrap();
            p.tool_request("one", Some("1"), r#"{"x":1}"#).unwrap();
            p.tool_request("two", Some("2"), r#"{"y":2}"#).unwrap();
            p.tool_respond("one", Some("1"), r#"{"ok":true}"#).unwrap();
            p.tool_respond("two", Some("2"), r#"{"ok":true}"#).unwrap();
        });
        assert_eq!(output.matches("[1][reasoning]").count(), 1);
        assert_eq!(output.matches("] request\n").count(), 2);
        assert_eq!(output.matches("] respond\n").count(), 2);
        assert!(output.contains("[1][reasoning]\n        a b\n"));
        assert!(output.contains("[1][tool][one][1] request\n        {\"x\":1}\n"));
        assert!(output.contains("[1][tool][two][2] request\n        {\"y\":2}\n"));
        assert!(
            output.find("[1][tool][one][1] request").unwrap()
                < output.find("[1][tool][two][2] request").unwrap()
        );
        assert!(
            output.find("[1][tool][two][2] request").unwrap()
                < output.find("[1][tool][one][1] respond").unwrap()
        );
    }

    #[test]
    fn long_deltas_wrap_with_a_matching_continuation_indent() {
        let output = printed("A", |p| {
            p.wrap_width(20);
            p.delta(Section::Reasoning, "0123456789abcdefghij").unwrap();
        });
        assert!(output.contains("[1][reasoning]\n        0123456789a\n        bcdefghij\n"));
    }

    #[test]
    fn respond_looks_up_the_tool_name_and_prints_plain_strings_unquoted() {
        let output = printed("A", |p| {
            p.tool_request("get_weather", Some("call_1"), r#"{"city":"Tokyo"}"#)
                .unwrap();
            let response = Value::String("sunny, 14-20C".to_string());
            p.tool_respond("tool", Some("call_1"), &response).unwrap();
        });
        assert!(output.contains("[1][tool][get_weather][call_1] respond\n        sunny, 14-20C\n"));
        assert!(!output.contains("[1][tool][tool]"));
        assert!(!output.contains("\"sunny"));
    }

    #[test]
    fn reasoning_after_a_tool_call_starts_the_next_turn() {
        let items = vec![
            RunItem::Reasoning(ReasoningItem {
                agent_name: "A".into(),
                raw_item: json!({"type": "reasoning", "summary": [{"text": "plan"}]}),
            }),
            RunItem::ToolCall(ToolCallItem {
                agent_name: "A".into(),
                raw_item: json!({"type": "function_call", "name": "get_weather", "call_id": "1", "arguments": "{}"}),
            }),
            RunItem::ToolCallOutput(ToolCallOutputItem {
                agent_name: "A".into(),
                raw_item: json!({"type": "function_call_output", "call_id": "1"}),
                output: json!("sunny"),
            }),
            RunItem::Reasoning(ReasoningItem {
                agent_name: "A".into(),
                raw_item: json!({"type": "reasoning", "content": [{"text": "relay", "type": "reasoning_text"}]}),
            }),
            RunItem::Message(MessageOutputItem {
                agent_name: "A".into(),
                raw_item: ItemHelpers::text_message("answer"),
            }),
        ];
        let output = printed("A", |p| {
            p.user("question").unwrap();
            write_items(p, &items).unwrap();
        });
        assert_eq!(output.matches("[1][reasoning]").count(), 1);
        assert!(output.contains("[1][reasoning]\n        plan\n"));
        assert!(output.contains("[2][reasoning]\n        relay\n"));
        assert!(output.contains("[2][text]\n        answer\n"));
    }

    /// A handoff is a tool call too: the transfer request and its result must be visible under
    /// the source agent, before the header switches, so a reader can see why the conversation
    /// moved to a different agent instead of the switch appearing to happen for no reason.
    #[test]
    fn a_handoff_shows_its_tool_call_before_switching_agents() {
        let items = vec![
            RunItem::HandoffCall(HandoffCallItem {
                agent_name: "Triage".into(),
                raw_item: json!({
                    "type": "function_call",
                    "name": "transfer_to_billing",
                    "call_id": "c1",
                    "arguments": "{}"
                }),
            }),
            RunItem::HandoffOutput(HandoffOutputItem {
                agent_name: "Triage".into(),
                raw_item: json!({
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": "{\"assistant\": \"Billing\"}"
                }),
                source_agent_name: "Triage".into(),
                target_agent_name: "Billing".into(),
            }),
            RunItem::Message(MessageOutputItem {
                agent_name: "Billing".into(),
                raw_item: ItemHelpers::text_message("You owe 10."),
            }),
        ];
        let output = printed("Triage", |p| {
            p.user("What do I owe?").unwrap();
            write_items(p, &items).unwrap();
        });
        let triage = output.find("[agent(Triage)]").expect("triage header");
        let request = output
            .find("[1][tool][transfer_to_billing][c1] request")
            .expect("request");
        let respond = output
            .find("[1][tool][transfer_to_billing][c1] respond")
            .expect("respond");
        let billing_assistant = output.find("\"assistant\": \"Billing\"").expect("respond body");
        let billing = output.find("[agent(Billing)]").expect("billing header");
        let answer = output.find("You owe 10.").expect("answer");
        assert!(
            triage < request && request < respond && respond < billing && billing < answer,
            "{output}"
        );
        assert!(billing_assistant > respond && billing_assistant < billing, "{output}");
    }

    #[test]
    fn final_output_text_keeps_plain_text_and_pretty_prints_json() {
        assert_eq!(final_output_text(&json!("answer")), "answer");
        assert_eq!(
            final_output_text(&json!({"temp": 18})),
            "{\n  \"temp\": 18\n}"
        );
        assert_eq!(final_output_text(&Value::Null), "");
    }

    #[test]
    fn final_output_is_extra_only_when_the_items_cannot_show_it() {
        // A plain text answer from a model message is already printed by write_items.
        assert!(!final_output_differs(
            None,
            &OutputOrigin::Message,
            &json!("answer")
        ));
        // An interrupted or cancelled run has no final output to add.
        assert!(!final_output_differs(
            None,
            &OutputOrigin::Message,
            &Value::Null
        ));
        // A guardrail rewrite left the model's own text in the items.
        assert!(final_output_differs(
            Some("redact"),
            &OutputOrigin::Message,
            &json!("answer")
        ));
        // Tool results became the answer without a message item.
        assert!(final_output_differs(
            None,
            &OutputOrigin::ToolResults {
                call_ids: vec!["call_1".into()]
            },
            &json!("sunny")
        ));
        // A structured value was printed by the model as compact JSON.
        assert!(final_output_differs(
            None,
            &OutputOrigin::Message,
            &json!({"temp": 18})
        ));
    }

    #[test]
    fn final_output_block_prints_the_value_under_its_own_label() {
        let output = printed("A", |p| {
            p.agent("A").unwrap();
            write_final_output_block(p, &json!({"temp": 18})).unwrap();
        });
        assert_eq!(
            output,
            concat!(
                "[agent(A)]\n",
                "[final output]\n",
                "        {\n",
                "          \"temp\": 18\n",
                "        }\n",
            )
        );
    }

    #[test]
    fn single_line_notes_share_the_header_and_multi_line_notes_keep_the_block() {
        let output = printed("", |p| {
            p.note("session").unwrap();
            p.note("backend: file\nreopen").unwrap();
            p.wrap_width(20);
            p.note("0123456789abcdefghij").unwrap();
        });
        assert!(output.contains("[note]  session\n"));
        assert!(output.contains("[note]\n        backend: file\n        reopen\n"));
        assert!(output.contains("[note]  0123456789a\n        bcdefghij\n"));
    }

    #[test]
    fn history_style_aligns_user_and_agent_contents() {
        let style = RoleStyle {
            indent: BODY_INDENT,
            inline: true,
            content_column: 27,
            one_line: true,
            ..Default::default()
        };
        let output = printed("", |p| {
            p.tag("stored", "4 shown of 6 stored items").unwrap();
            p.user_styled("My name is Mina.", &style).unwrap();
            p.role_styled("agent(Assistant)", "Hello Mina.", &style)
                .unwrap();
        });
        assert!(
            output.contains("[stored] 4 shown of 6 stored items\n"),
            "{output}"
        );
        assert!(!output.contains("[note]"), "{output}");
        assert_eq!(history_header("assistant"), "agent(Assistant)");
        assert_eq!(history_header("user"), "user");
        let lines: Vec<&str> = output.lines().collect();
        let user = lines.iter().find(|line| line.contains("[user]")).unwrap();
        let agent = lines
            .iter()
            .find(|line| line.contains("[agent(Assistant)]"))
            .unwrap();
        assert!(user.starts_with(BODY_INDENT));
        assert!(agent.starts_with(BODY_INDENT));
        assert_eq!(
            user.find("My name").unwrap(),
            agent.find("Hello Mina").unwrap()
        );
        assert!(!output.contains("[assistant]"));
        assert!(!output.contains("user:"));
    }

    #[test]
    fn tag_and_role_styled_color_the_labels() {
        let mut printer = Printer::to(Vec::new(), "");
        printer.with_color();
        printer.wrap_width(80);
        printer.tag("stored", "2 stored items").unwrap();
        printer
            .user_styled("My name is Mina.", &RoleStyle::default())
            .unwrap();
        printer
            .role_styled("agent(Assistant)", "Hello Mina.", &RoleStyle::default())
            .unwrap();
        let output = String::from_utf8(printer.into_inner()).unwrap();
        assert!(output.contains(&format!("{}[stored]{}", ANSI.note, ANSI.reset)));
        assert!(output.contains(&format!("{}[user]{}", ANSI.role, ANSI.reset)));
        assert!(output.contains(&format!("{}[agent(Assistant)]{}", ANSI.role, ANSI.reset)));
        assert!(!output.contains("[note]"), "{output}");
    }

    #[test]
    fn a_plain_note_keeps_its_own_colored_label() {
        let mut printer = Printer::to(Vec::new(), "");
        printer.with_color();
        printer.note("session").unwrap();
        let output = String::from_utf8(printer.into_inner()).unwrap();
        assert!(
            output.contains(&format!("{}[note]{}  session", ANSI.note, ANSI.reset)),
            "{output}"
        );
    }

    #[test]
    fn role_style_controls_whether_the_text_breaks_to_a_new_line() {
        assert_eq!(
            printed("", |p| p.user("hello").unwrap()),
            "[user]\n        hello\n"
        );
        let inline = RoleStyle {
            inline: true,
            ..Default::default()
        };
        assert_eq!(
            printed("", |p| p.user_styled("hello", &inline).unwrap()),
            "[user] hello\n"
        );
    }

    #[test]
    fn role_style_indent_prefixes_header_and_body() {
        let style = RoleStyle {
            indent: INDENT,
            ..Default::default()
        };
        assert_eq!(
            printed("", |p| p.user_styled("hello", &style).unwrap()),
            "    [user]\n            hello\n"
        );
    }

    #[test]
    fn one_line_style_folds_breaks_and_trims_with_ellipses() {
        let trim = RoleStyle {
            one_line: true,
            max_width: 20,
            ..Default::default()
        };
        assert_eq!(
            one_line_text("first line\nsecond line\n0123456789abcdefghij", &trim, 0),
            "first line...seco..."
        );
        let derived = RoleStyle {
            one_line: true,
            ..Default::default()
        };
        assert_eq!(
            one_line_text("0123456789abcdefghij", &derived, 8),
            "01234..."
        );
        let output = printed("", |p| {
            p.user_styled(
                "first line\nsecond line",
                &RoleStyle {
                    one_line: true,
                    max_width: 40,
                    ..Default::default()
                },
            )
            .unwrap()
        });
        assert_eq!(output, "[user]\n        first line...second line\n");
    }

    #[test]
    fn history_label_counts_printed_lines_and_accounts_for_skipped_items() {
        assert_eq!(history_summary(2, 2), "2 stored items");
        assert_eq!(history_summary(4, 6), "4 shown of 6 stored items");
        assert_eq!(history_summary(0, 2), "0 shown of 2 stored items");
    }

    #[test]
    fn stored_reasoning_items_expose_their_text() {
        let (role, text) = stored_item_text(&json!({
            "type": "reasoning",
            "summary": [{"text": "internal thought", "type": "summary_text"}]
        }));
        assert_eq!(role, "reasoning");
        assert_eq!(text, "internal thought");

        let (role, text) = stored_item_text(&json!({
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
    fn history_prints_reasoning_instead_of_skipping_it() {
        let (role, text) = stored_item_text(&json!({
            "type": "reasoning",
            "summary": [{"text": "internal thought", "type": "summary_text"}]
        }));
        assert_eq!(history_header(&role), "reasoning");
        assert!(!text.is_empty());
        let style = RoleStyle {
            indent: BODY_INDENT,
            inline: true,
            content_column: 27,
            one_line: true,
            ..Default::default()
        };
        let output = printed("", |p| p.role_styled("reasoning", &text, &style).unwrap());
        assert!(output.contains("[reasoning]"));
        assert!(output.contains("internal thought"));
    }

    #[test]
    fn history_entries_keep_reasoning_so_the_count_matches_the_lines() {
        let items = vec![
            json!({"role": "user", "content": "My name is Mina."}),
            json!({
                "type": "reasoning",
                "summary": [{"text": "think", "type": "summary_text"}]
            }),
            json!({"role": "assistant", "content": [{"text": "Hello Mina."}]}),
            json!({"role": "user", "content": "What is my name?"}),
            json!({
                "type": "reasoning",
                "summary": [{"text": "recall", "type": "summary_text"}]
            }),
            json!({"role": "assistant", "content": [{"text": "Mina."}]}),
        ];
        let entries = history_entries(&items);
        assert_eq!(entries.len(), 6);
        assert_eq!(entries[1].0, "reasoning");
        assert_eq!(entries[4].0, "reasoning");
        assert_eq!(
            history_summary(entries.len(), items.len()),
            "6 stored items"
        );
    }

    #[test]
    fn answer_layout_prints_reasoning_and_is_unchanged_without_it() {
        let with_reasoning = printed("A", |p| {
            let items = vec![
                RunItem::Reasoning(ReasoningItem {
                    agent_name: "A".into(),
                    raw_item: json!({"type": "reasoning", "summary": [{"text": "plan"}]}),
                }),
                RunItem::Message(MessageOutputItem {
                    agent_name: "A".into(),
                    raw_item: ItemHelpers::text_message("answer"),
                }),
            ];
            for item in &items {
                write_reasoning_item(p, item).unwrap();
            }
            p.text("answer").unwrap();
        });
        assert_eq!(
            with_reasoning,
            concat!(
                "[agent(A)]\n",
                "    [1][reasoning]\n",
                "        plan\n",
                "    [1][text]\n",
                "        answer\n",
            )
        );
        assert_eq!(
            printed("A", |p| p.text("answer").unwrap()),
            "[agent(A)]\n    [1][text]\n        answer\n"
        );
    }
}
