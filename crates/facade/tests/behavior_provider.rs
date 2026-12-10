//! Model providers and string model-name resolution.

use std::sync::Arc;

use opai_agents::testing::{ItemHelpers, ModelStep, ScriptedModel};
use opai_agents::{
    Agent, AgentsError, ModelProvider, ModelRef, MultiProvider, RunOptions, Runner, UserError,
};

/// A test provider that always returns a scripted model.
struct ScriptedProvider;

#[opai_agents::async_trait]
impl ModelProvider for ScriptedProvider {
    async fn get_model(
        &self,
        model_name: Option<&str>,
    ) -> Result<Arc<dyn opai_agents::Model>, UserError> {
        let _ = model_name;
        Ok(Arc::new(ScriptedModel::new([ModelStep::from(
            ItemHelpers::text_message("from provider"),
        )])))
    }
}

/// A name in `Agent.model` resolves through `RunOptions.model_provider`.
#[tokio::test]
async fn agent_model_name_resolves_via_provider() {
    let agent = Agent::new("named").model("scripted-model");
    let mut opts = RunOptions::default();
    opts.model_provider = Some(Arc::new(ScriptedProvider));

    let result = Runner::run(&agent, "go", opts).await.expect("run");
    assert_eq!(result.final_output_as_str(), Some("from provider"));
}

/// `RunOptions.model` may be a name as well as an instance.
#[tokio::test]
async fn run_config_model_name_resolves_via_provider() {
    let agent = Agent::new("plain");
    let mut opts = RunOptions::default();
    opts.model_provider = Some(Arc::new(ScriptedProvider));
    opts.model_ref = Some(ModelRef::Name("scripted-model".into()));

    let result = Runner::run(&agent, "go", opts).await.expect("run");
    assert_eq!(result.final_output_as_str(), Some("from provider"));
}

/// `RunOptions.model` may also be a ready instance.
#[tokio::test]
async fn run_config_model_instance_wins() {
    let model = Arc::new(ScriptedModel::new([ModelStep::from(
        ItemHelpers::text_message("instance"),
    )]));
    let agent = Agent::new("plain");
    let mut opts = RunOptions::default();
    opts.model_provider = Some(Arc::new(ScriptedProvider));
    opts.model_ref = Some(ModelRef::Instance(model as Arc<dyn opai_agents::Model>));

    let result = Runner::run(&agent, "go", opts).await.expect("run");
    assert_eq!(result.final_output_as_str(), Some("instance"));
}

/// Without any model the error names the ways to fix it.
#[tokio::test]
async fn unresolved_model_reports_actionable_error() {
    let agent = Agent::new("no-model");
    let err = Runner::run(&agent, "go", RunOptions::default())
        .await
        .expect_err("must fail");
    assert!(matches!(err, AgentsError::User(_)), "{err}");
    // The message has to say how to fix it; the field it names is `Agent.model`.
    assert!(err.to_string().contains("Agent::model"), "{err}");
}

/// MultiProvider routes `prefix/model` and defaults unprefixed names to `openai`.
#[test]
fn multi_provider_splits_names() {
    let router = MultiProvider::new().register("test", Arc::new(ScriptedProvider));
    assert_eq!(router.split("test/thing"), ("test", "thing"));
    assert_eq!(router.split("thing"), ("openai", "thing"));
    assert_eq!(router.split("a/b/c"), ("a", "b/c"));
}

#[tokio::test]
async fn multi_provider_routes_registered_prefix() {
    let router = MultiProvider::new().register("test", Arc::new(ScriptedProvider));
    assert!(router.get_model(Some("test/x")).await.is_ok());
    let err = router
        .get_model(Some("unknown/x"))
        .await
        .err()
        .expect("unregistered prefix must fail");
    assert!(err.to_string().contains("Unknown model provider"), "{err}");
}

/// A provider with no configured model name must say so.
#[tokio::test]
async fn provider_without_name_is_an_error() {
    let router = MultiProvider::new().register("test", Arc::new(ScriptedProvider));
    let err = router.get_model(None).await.err().expect("must fail");
    assert!(err.to_string().contains("requires a model name"), "{err}");
}

/// The default provider reports a clear message when it cannot resolve names.
#[tokio::test]
async fn missing_provider_is_actionable() {
    let provider = opai_agents::MissingProvider;
    let err = provider
        .get_model(Some("openai/gpt-x"))
        .await
        .err()
        .expect("must fail");
    assert!(err.to_string().contains("No ModelProvider"), "{err}");
}

/// Two `Runtime` instances keep their default providers independent (Rust-only, D-047 follow-up:
/// the process-wide `Runtime::global()` still backs `set_default_model_provider_factory`).
#[tokio::test]
async fn separate_runtimes_do_not_share_a_default_provider() {
    use opai_agents::Runtime;

    let a = Runtime::new();
    let b = Runtime::new();
    assert!(a.set_model_provider(Arc::new(ScriptedProvider)));
    assert!(a.provider().get_model(Some("anything")).await.is_ok());
    let err = b
        .provider()
        .get_model(Some("anything"))
        .await
        .err()
        .expect("b has no provider of its own");
    assert!(err.to_string().contains("No ModelProvider"), "{err}");
}

/// Remembers the names it was asked for and hands out one shared scripted model.
struct RecordingProvider {
    names: std::sync::Mutex<Vec<String>>,
    model: Arc<ScriptedModel>,
}

#[opai_agents::async_trait]
impl ModelProvider for RecordingProvider {
    async fn get_model(
        &self,
        model_name: Option<&str>,
    ) -> Result<Arc<dyn opai_agents::Model>, UserError> {
        self.names
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(model_name.unwrap_or_default().to_string());
        Ok(self.model.clone())
    }
}

fn recording_provider() -> Arc<RecordingProvider> {
    Arc::new(RecordingProvider {
        names: std::sync::Mutex::new(Vec::new()),
        model: Arc::new(ScriptedModel::new([ModelStep::from(
            ItemHelpers::text_message("ok"),
        )])),
    })
}

/// Rust-only (X-006): `name:<effort>` resolves `name` and sets the reasoning effort.
#[tokio::test]
async fn model_name_effort_suffix_is_stripped_and_applied() {
    use opai_agents::ReasoningEffort;

    let provider = recording_provider();
    let agent = Agent::new("thinker").model("o4-mini:high");
    let mut opts = RunOptions::default();
    opts.model_provider = Some(provider.clone());

    Runner::run(&agent, "go", opts).await.expect("run");
    assert_eq!(*provider.names.lock().unwrap(), vec!["o4-mini".to_string()]);
    let settings = provider.model.last_call().expect("called").model_settings;
    assert_eq!(
        settings.reasoning.and_then(|r| r.effort),
        Some(ReasoningEffort::High)
    );
}

/// An explicit effort wins over the suffix; a tag that is not an effort is left alone.
#[tokio::test]
async fn explicit_effort_wins_and_other_tags_are_untouched() {
    use opai_agents::ReasoningEffort;

    let provider = recording_provider();
    let agent = Agent::new("thinker").model("o4-mini:high");
    let mut opts = RunOptions::default();
    opts.model_settings = Some(opai_agents::ModelSettings {
        reasoning: Some(opai_agents::model_settings::Reasoning::effort(
            ReasoningEffort::Low,
        )),
        ..Default::default()
    });
    opts.model_provider = Some(provider.clone());
    Runner::run(&agent, "go", opts).await.expect("run");
    let settings = provider.model.last_call().expect("called").model_settings;
    assert_eq!(
        settings.reasoning.and_then(|r| r.effort),
        Some(ReasoningEffort::Low)
    );

    let provider = recording_provider();
    let agent = Agent::new("local").model("llama3:8b");
    let mut opts = RunOptions::default();
    opts.model_provider = Some(provider.clone());
    Runner::run(&agent, "go", opts).await.expect("run");
    assert_eq!(
        *provider.names.lock().unwrap(),
        vec!["llama3:8b".to_string()]
    );
    let settings = provider.model.last_call().expect("called").model_settings;
    assert!(settings.reasoning.is_none());
}

/// Rust-only (X-008): `get_model` is async, so a provider can await (fetch a token, look a
/// deployment up) before it hands out the model.
struct SlowProvider {
    calls: std::sync::atomic::AtomicUsize,
}

#[opai_agents::async_trait]
impl ModelProvider for SlowProvider {
    async fn get_model(
        &self,
        _model_name: Option<&str>,
    ) -> Result<Arc<dyn opai_agents::Model>, UserError> {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Arc::new(ScriptedModel::new([ModelStep::from(
            ItemHelpers::text_message("after await"),
        )])))
    }
}

#[tokio::test]
async fn an_async_provider_is_awaited_by_the_runner() {
    let provider = Arc::new(SlowProvider {
        calls: Default::default(),
    });
    let agent = Agent::new("a").model("deployment-x");
    let mut opts = RunOptions::default();
    opts.model_provider = Some(provider.clone());
    let result = Runner::run(&agent, "go", opts).await.expect("run");
    assert_eq!(result.final_output_as_str(), Some("after await"));
    assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// Concurrent cache misses on `CachedProvider` still end up sharing one model instance.
#[tokio::test]
async fn cached_provider_shares_one_instance_across_concurrent_misses() {
    use opai_agents::model::provider::CachedProvider;

    let cached = Arc::new(CachedProvider::new(Arc::new(SlowProvider {
        calls: Default::default(),
    })));
    let (a, b) = tokio::join!(cached.get_model(Some("m")), cached.get_model(Some("m")));
    let (a, b) = (a.expect("a"), b.expect("b"));
    let c = cached.get_model(Some("m")).await.expect("c");
    assert!(
        Arc::ptr_eq(&a, &b),
        "both concurrent callers share the stored model"
    );
    assert!(Arc::ptr_eq(&a, &c), "later callers hit the cache");
}
