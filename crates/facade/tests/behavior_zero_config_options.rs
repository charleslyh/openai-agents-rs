//! Provider discovery for `zero_config_options`: it reads the environment without running an agent
//! (Rust-only, X-015).

#![cfg(feature = "providers")]

/// Both halves live in one test on purpose: `cargo test` runs the tests of a binary in parallel
/// threads, and the environment is process-wide.
#[test]
fn without_a_key_it_says_what_to_set_and_offline_builds_a_provider() {
    for var in [
        "AGENTS_OFFLINE",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "AGENTS_PROVIDER_1_ENDPOINT",
    ] {
        std::env::remove_var(var);
    }

    // Nothing configured: the error names the variables that would fix it.
    let error = opai_agents::zero_config_options().expect_err("no provider is configured");
    let message = error.to_string();
    assert!(message.contains("DEEPSEEK_API_KEY"), "{message}");
    assert!(message.contains("AGENTS_PROVIDER_1_ENDPOINT"), "{message}");

    // Offline, one call is enough: the options carry a provider and a model, without a key or a
    // network request.
    std::env::set_var("AGENTS_OFFLINE", "1");
    let options = opai_agents::zero_config_options();
    std::env::remove_var("AGENTS_OFFLINE");

    let options = options.expect("the offline provider needs no key");
    assert!(options.run_config.model.provider.is_some());
    assert!(options.run_config.model.model_ref.is_some());
}
