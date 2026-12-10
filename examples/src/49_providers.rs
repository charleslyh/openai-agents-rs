//! Several model providers behind one router (Rust-only)
//!
//! `opai_agents::providers` answers "which server serves this model name?". It holds a table of
//! presets (base URL, key variable, protocol, capabilities, the model-name prefixes each one
//! owns), and a `ProviderRegistry` that turns the ones you registered into a single
//! `ModelProvider` which routes by name.
//!
//! Routing is a two-step decision, and the second step is not a lookup: the router picks a
//! provider, then hands the model name over **unmodified**. Nothing here checks that the name
//! exists -- that is the provider's business, or the server's.
//!
//! * `fast/anything` goes to the provider registered as `fast` (an explicit prefix).
//! * `deepseek-chat` carries no prefix, but the table recognizes the `deepseek-*` shape and routes
//!   it there.
//! * `my-private-model` matches nothing the table knows, so the registry's default takes it --
//!   the branch a self-hosted model name relies on.
//! * `nope/some-model` has an unknown prefix, which fails that run with an error listing what is
//!   registered -- what a typo in a configuration looks like, rather than a silent fallback. The
//!   example prints it and carries on: a bad name in a request says nothing about the others. It
//!   fails before any provider is asked for a model, so no request is made.
//!
//! `ProviderRegistry::from_env()` registers every preset whose key variable is set, which is what
//! `zero_config_options()` does. This example builds the registry by hand: three providers that
//! each hand out the configured model (and say which name they resolved), and one more entry that
//! is a real HTTP provider for a local server, built but never called.
//!
//! Observe: Four `[route]` lines: `fast`, `deepseek` and `smart` (the default) answer the first
//!   three; the fourth comes back `[refused]` with an error naming the registered providers, and
//!   the example ends normally. A bad name is a configuration error, not a reason to crash -- the
//!   caller decides what to do with it.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example providers
//! ```

mod common;

use common::print;

use std::sync::Arc;

use async_trait::async_trait;
use opai_agents::providers::{infer_preset, Capabilities, Provider, ProviderRegistry, PRESETS};
use opai_agents::{Agent, ModelProvider, RunOptions, Runner, UserError};

/// A provider that hands out the configured model, and says which name reached it.
struct Tagged {
    tag: &'static str,
    model: Arc<dyn opai_agents::Model>,
}

#[async_trait]
impl ModelProvider for Tagged {
    async fn get_model(
        &self,
        name: Option<&str>,
    ) -> Result<Arc<dyn opai_agents::Model>, UserError> {
        print::tag(self.tag, &format!("asked for {name:?}"));
        Ok(Arc::clone(&self.model))
    }
}

/// The table the router consults: what the SDK already knows about third-party servers.
fn preset_table() -> String {
    let mut lines: Vec<String> = PRESETS
        .iter()
        .map(|spec| {
            format!(
                "{:<11} {:?}  {}  {} capabilities",
                spec.name,
                spec.api,
                spec.key_env.unwrap_or("(no key)"),
                spec.capabilities.supported().count()
            )
        })
        .collect();
    // `infer_preset` is the lookup an unprefixed model name goes through.
    for name in ["deepseek-chat", "gemini-2.0-flash", "my-private-model"] {
        lines.push(format!(
            "`{name}` belongs to: {}",
            infer_preset(name).map_or("nobody the table knows", |spec| spec.name)
        ));
    }
    lines.join("\n")
}

/// A registered provider that answers with the configured model under `tag`.
fn tagged(model: &Arc<dyn opai_agents::Model>, tag: &'static str) -> Arc<dyn ModelProvider> {
    Arc::new(Tagged {
        tag,
        model: Arc::clone(model),
    })
}

/// The registry this example routes through.
fn registry() -> Result<ProviderRegistry, Box<dyn std::error::Error>> {
    let model = common::model()?;
    Ok(ProviderRegistry::new()
        .register("fast", tagged(&model, "fast"), Capabilities::full())
        .register("deepseek", tagged(&model, "deepseek"), Capabilities::full())
        .register("smart", tagged(&model, "smart"), Capabilities::full())
        // A real provider for a local OpenAI-compatible server (Ollama, vLLM, ...). Building it
        // opens no connection; the first run that routes here does.
        .register(
            "local",
            Provider::custom("local", "http://127.0.0.1:11434/v1")?
                .api_key("not-needed")
                .build()?,
            Capabilities::full(),
        )
        .with_default("smart")?)
}

/// Route one model name through `router` and print what came back.
///
/// A routing mistake is a configuration error, not a reason to end the program: the caller keeps
/// going with the next name. `Runner::run` returns the router's `UserError` unchanged, so the
/// message here is the same one a misconfigured deployment would see.
async fn route(router: &Arc<dyn ModelProvider>, name: &str) {
    // The agent sets no model of its own: `RunOptions::model` decides it for this run.
    let agent = Agent::new("Assistant")
        .instructions("Answer briefly.")
        .model_settings(common::model_settings());
    let options = RunOptions::new()
        .model_provider(Some(Arc::clone(router)))
        .model(name);
    print::tag("route", name);
    match Runner::run(&agent, "Say hello in one word.", options).await {
        Ok(result) => print::tag_block("answer", result.final_output_as_str().unwrap_or_default()),
        // Resolution failed before any provider was asked, so nothing was sent and nothing is
        // retried here: fix the name or the registry, then run again.
        Err(error) => print::tag_block("refused", &error.to_string()),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    print::tag_block(
        "presets (name, protocol, key variable, capabilities)",
        &preset_table(),
    );

    let registry = registry()?;
    print::tag(
        "registered",
        &registry.names().collect::<Vec<_>>().join(", "),
    );
    let router = registry.into_provider()?;

    // Four names, four different decisions. None of them is checked against a model catalogue:
    // the router only picks a provider, then forwards the name as it stands.
    //
    // * `fast/any-model` -- an explicit prefix. `fast` selects the provider; the rest of the name
    //   is passed through untouched, so a provider that ignores it serves the same model anyway.
    // * `deepseek-chat` -- no prefix. The preset table recognizes the `deepseek-*` shape and routes
    //   it there, which is why the unprefixed name lands somewhere other than the default.
    // * `my-private-model` -- no prefix and no owner in the table, so the registry's default
    //   (`smart`) takes it. This is the branch a self-hosted model name relies on.
    // * `nope/some-model` -- a prefix nobody registered, which is what a typo in a configuration
    //   looks like. It fails the run rather than falling back to the default; resolution happens
    //   before any provider is asked for a model, so this one costs no request.
    for name in [
        "fast/any-model",
        "deepseek-chat",
        "my-private-model",
        "nope/some-model",
    ] {
        route(&router, name).await;
    }
    Ok(())
}
