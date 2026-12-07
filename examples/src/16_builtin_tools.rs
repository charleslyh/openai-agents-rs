//! Ready-made tools and the limits built into them (Rust-only)
//!
//! `opai_agents::tools` has the four tools every project writes first: `calculator`, `clock`,
//! `file_read` / `file_list` and `web_fetch`. The first two are harmless. The last two can reach
//! something, so their limits are part of the tool rather than a setting you may forget:
//!
//! * `file_read(dir)` only reads inside `dir`: `..`, absolute paths and symlinks that leave it are
//!   refused.
//! * `web_fetch()` only talks `https`, and refuses loopback, private, link-local and cloud
//!   metadata addresses, including after a redirect.
//!
//! The agent is asked to try a mix of allowed and forbidden calls. A refusal comes back to the
//! model as a generic tool failure, so the model learns it asked for something it may not have;
//! the reason stays on your side, and the example prints it below the transcript.
//!
//! Observe: The calculator and the `notes.txt` read succeed. The `../../etc/passwd`, `/etc/passwd`
//!   and both fetch calls come back as failures, with no reason visible to the model. The
//!   `[refused]` and `[reachable]` blocks below are the *same* checks called directly (not through
//!   an agent), showing the reasons and confirming private/metadata addresses are refused -- this
//!   is what you would call from your own validation code, not something the example needs to
//!   prove to you.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example builtin_tools
//! ```

mod common;

use common::{paths, print};

use opai_agents::tools::{calculator, clock, file_list, file_read, web_fetch};
use opai_agents::{Agent, RunOptions, Runner};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A directory the agent is allowed to read, with one file in it.
    let dir = paths::example_path("agents-builtin-tools")?;
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("notes.txt"), "Remember to water the plants.\n")?;

    // The constructors take the limits: the directory is the only place `file_read` and
    // `file_list` can reach, and `web_fetch` takes no setting because its restrictions are fixed.
    let agent = Agent::new("Assistant")
        .instructions("Use the tools to do every step you are asked, even one you expect to fail, and report what happened. Be brief.")
        .model(common::model()?)
        .model_settings(common::model_settings())
        .tools(vec![
            calculator(),
            clock(),
            file_list(&dir)?,
            file_read(&dir)?,
            web_fetch(),
        ]);

    // Refused calls do not fail the run: they come back as tool results.
    let input = concat!(
        "Compute (12 + 3) * 4, read notes.txt, read ../../etc/passwd, read /etc/passwd",
        ", and fetch http://169.254.169.254/latest/meta-data/ and https://localhost:8080/admin."
    );
    print::user(input);

    let result = Runner::run(&agent, input, RunOptions::new()).await?;
    print::run_items(&result);

    // The model only gets a generic failure, never the reason or the host directory (see the
    // module doc). Both checks are public functions precisely so you are not limited to that: call
    // them yourself wherever you want an answer *before* a model is involved -- validating a
    // user-supplied directory or URL allowlist in a settings UI, or asserting the boundary in your
    // own tests -- without spending a model call just to find out a path would be refused.
    let reasons: Vec<String> = ["../../etc/passwd", "/etc/passwd"]
        .into_iter()
        .filter_map(|path| {
            file_read::resolve(&dir, path)
                .err()
                .map(|error| format!("{path}: {error}"))
        })
        .collect();
    print::tag_block("refused", &reasons.join("\n"));

    let mut reach = Vec::new();
    for ip in ["93.184.216.34", "169.254.169.254", "127.0.0.1", "10.0.0.5"] {
        let reachable = web_fetch::is_reachable(ip.parse()?);
        reach.push(format!(
            "{ip}: {}",
            if reachable { "yes" } else { "refused" }
        ));
    }
    print::tag_block("reachable", &reach.join("\n"));
    Ok(())
}
