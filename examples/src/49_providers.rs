//! Several model providers behind one router (Rust-only)
//!
//! `opai_agents::providers` answers "which server serves this model name?". It holds a table of
//! presets (base URL, key variable, protocol, capabilities, the model-name prefixes each one
//! owns), and a `ProviderRegistry` that turns the ones you registered into a single
//! `ModelProvider` which routes by name:
//!
//! * `fast/anything` goes to the provider registered as `fast` (an explicit prefix);
//! * `deepseek-chat` carries no prefix, but the table knows it belongs to `deepseek`;
//! * a name that matches nothing falls to an error that lists what is registered.
//!
//! `ProviderRegistry::from_env()` registers every preset whose key variable is set, which is what
//! `zero_config_options()` does. This example builds the registry by hand: three providers that
//! each hand out the configured model (and say which name they resolved), and one more entry that
//! is a real HTTP provider for a local server, built but never called.
//!
//! Observe: Each route line names the provider that served it: the prefixed name and the unprefixed
//!   `deepseek-chat` land on different providers, and the unknown prefix ends with an error listing
//!   the registered names.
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
use opai_agents::{Agent, Model, ModelProvider, RunOptions, Runner, UserError};

/// A provider that hands out the configured model, and says which name reached it.
struct Tagged {
    tag: &'static str,
    model: Arc<dyn Model>,
}

#[async_trait]
impl ModelProvider for Tagged {
    async fn get_model(&self, name: Option<&str>) -> Result<Arc<dyn Model>, UserError> {
        print::tag(self.tag, &format!("asked for {name:?}"));
        Ok(Arc::clone(&self.model))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ---- The table: what the SDK knows about third-party servers. ----
    let mut table: Vec<String> = PRESETS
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
    for name in ["deepseek-chat", "gemini-2.0-flash", "my-private-model"] {
        table.push(format!(
            "`{name}` belongs to: {}",
            infer_preset(name).map_or("nobody the table knows", |spec| spec.name)
        ));
    }
    print::tag_block(
        "presets (name, protocol, key variable, capabilities)",
        &table.join("\n"),
    );

    // ---- A registry built by hand. ----
    let model = common::model()?;
    let tagged = |tag| -> Arc<dyn ModelProvider> {
        Arc::new(Tagged {
            tag,
            model: Arc::clone(&model),
        })
    };
    let registry = ProviderRegistry::new()
        .register("fast", tagged("fast"), Capabilities::full())
        .register("deepseek", tagged("deepseek"), Capabilities::full())
        .register("smart", tagged("smart"), Capabilities::full())
        // A real provider for a local OpenAI-compatible server (Ollama, vLLM, ...). Building it
        // opens no connection; the first run that routes here does.
        .register(
            "local",
            Provider::custom("local", "http://127.0.0.1:11434/v1")?
                .api_key("not-needed")
                .build()?,
            Capabilities::full(),
        )
        .with_default("smart")?;
    print::tag(
        "registered",
        &registry.names().collect::<Vec<_>>().join(", "),
    );
    let router = registry.into_provider()?;

    // ---- One agent, three routes. ----
    let agent = Agent::new("Assistant")
        .instructions("Answer briefly.")
        .model_settings(common::model_settings());
    for model in ["fast/any-model", "smart/any-model", "deepseek-chat"] {
        let options = RunOptions::new()
            .provider(Some(Arc::clone(&router)))
            .model(model);
        print::tag("route", model);
        let result = Runner::run(&agent, "Say hello in one word.", options).await?;
        print::tag_block("answer", result.final_output_as_str().unwrap_or_default());
    }

    // An unknown prefix is an error that says what is registered, not a silent fallback.
    match router.get_model(Some("nope/some-model")).await {
        Ok(_) => print::tag_block("nope/some-model", "resolved (unexpected)"),
        Err(error) => print::tag_block("nope/some-model", &error.to_string()),
    }
    Ok(())
}
