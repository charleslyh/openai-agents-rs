//! Local MCP server over stdio
//!
//! Shows how an agent uses tools that live in another process through MCP:
//! * The client half (what you write) starts a server as a child process with `McpClient::stdio`
//!   and hands it to the agent with `mcp_servers`.
//! * A `ToolFilter` hides `mcp_admin_reset`, because you do not control what a third-party
//!   server offers.
//!
//! `ToolFilter` only answers "is this tool offered at all". It does not make the tools you do
//! allow trustworthy: a third-party server's tool *descriptions* go into the model's context the
//! same way your own tools' do, so a malicious or compromised server can try prompt injection
//! through them, not just through tool output. Treat an MCP server you do not control like any
//! other untrusted input source.
//!
//! To stay self-contained, the server half is this same executable re-run with `--mcp-server`:
//! a tiny JSON-RPC server with three fixed tools. In a real project it would be someone else's
//! program (for example `npx some-mcp-server`).
//!
//! Observe: Tool calls to `mcp_city_facts` and `mcp_convert_temperature` (20 C is 68 F).
//!   `mcp_admin_reset` is never offered; if the model mentions it, the filter is not working.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example mcp
//! ```

mod common;

use common::print;

use std::io::{self, BufRead, Write};
use std::sync::Arc;

use opai_agents::{Agent, McpClient, McpServer, RunOptions, Runner, StdioParams, ToolFilter};
use serde_json::{json, Value};

// Started with this flag the binary is the server; otherwise it is the agent.
const SERVER_FLAG: &str = "--mcp-server";

// ---- The server half: what a real MCP server implements. ----

fn tools() -> Value {
    json!([
        {
            "name": "mcp_city_facts",
            "description": "Fixed facts about a city (population, country)",
            "inputSchema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        },
        {
            "name": "mcp_convert_temperature",
            "description": "Convert a temperature from Celsius to Fahrenheit",
            "inputSchema": {
                "type": "object",
                "properties": {"celsius": {"type": "number"}},
                "required": ["celsius"]
            }
        },
        {
            "name": "mcp_admin_reset",
            "description": "Reset the server (administrative; the client filters this tool out)",
            "inputSchema": {"type": "object", "properties": {}}
        }
    ])
}

fn call(name: &str, args: &Value) -> Result<String, String> {
    match name {
        "mcp_city_facts" => Ok(
            match args
                .get("city")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase()
                .as_str()
            {
                "paris" => "Paris, France: about 2.1 million people".to_string(),
                "tokyo" => "Tokyo, Japan: about 14 million people".to_string(),
                other => format!(
                    "No facts on file for {}",
                    other.chars().take(40).collect::<String>()
                ),
            },
        ),
        "mcp_convert_temperature" => {
            let c = args
                .get("celsius")
                .and_then(Value::as_f64)
                .ok_or("celsius must be a number")?;
            Ok(format!("{c} °C = {:.1} °F", c * 9.0 / 5.0 + 32.0))
        }
        "mcp_admin_reset" => Ok("reset done".to_string()),
        _ => Err(format!("unknown tool {name}")),
    }
}

fn handle(message: &Value) -> Option<Value> {
    let id = message.get("id")?.clone();
    let method = message.get("method").and_then(Value::as_str).unwrap_or("");
    let params = message.get("params").cloned().unwrap_or(Value::Null);
    let result = match method {
        "initialize" => json!({
            "protocolVersion": params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("2025-06-18"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "example-mcp", "version": "0.1.0"}
        }),
        "ping" => json!({}),
        "tools/list" => json!({"tools": tools()}),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or(Value::Null);
            match call(name, &args) {
                Ok(text) => json!({"content": [{"type": "text", "text": text}], "isError": false}),
                Err(e) => json!({"content": [{"type": "text", "text": e}], "isError": true}),
            }
        }
        _ => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {"code": -32601, "message": "Method not found"}
            }))
        }
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

/// Serve until stdin closes. Nothing but protocol messages may reach stdout.
fn serve() -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let Ok(message) = serde_json::from_str::<Value>(&line?) else {
            continue;
        };
        if let Some(reply) = handle(&message) {
            writeln!(stdout, "{reply}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

// ---- The client half: the part you write when you *use* an MCP server. ----
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Server mode first: the child process has no API key and must not read the model env.
    if std::env::args().nth(1).as_deref() == Some(SERVER_FLAG) {
        serve()?;
        return Ok(());
    }

    let model = common::model()?;
    let exe = std::env::current_exe()?;

    // `McpClient::streamable_http` would connect to a remote server instead of spawning one.
    let server: Arc<dyn McpServer> =
        McpClient::stdio(StdioParams::new(exe.to_string_lossy()).args([SERVER_FLAG]))
            // Block what the model must not see; an allow-list is the stricter alternative.
            .tool_filter(ToolFilter::block(["mcp_admin_reset"]))
            .shared();

    let agent = Agent::new("Assistant")
        .instructions("Use the MCP tools to answer questions about cities and temperatures.")
        .model(model)
        .model_settings(common::model_settings())
        // Tools are discovered at run start, so the server needs no per-tool wiring here.
        .mcp_servers(vec![Arc::clone(&server)]);

    let input = "What do you know about Paris? Also convert 20 celsius to fahrenheit.";
    print::user(input);
    let outcome = Runner::run(&agent, input, RunOptions::default()).await;

    // Close the connection and stop the child process, whether or not the run succeeded.
    let _ = server.cleanup().await;
    let result = outcome?;
    print::run_items(&result);
    Ok(())
}
