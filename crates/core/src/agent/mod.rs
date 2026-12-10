//! Agent definition (Python: `agents.agent.Agent` subset).

pub mod capability;
mod deferred;

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

pub use capability::{Capability, CapabilityParts, MountedCapability, NamedCapability};
pub use deferred::LOAD_CAPABILITY_TOOL;

use crate::agent_output::AgentOutputSchemaBase;
use crate::error::AgentsError;
use crate::guardrail::{InputGuardrail, OutputGuardrail};
use crate::handoffs::Handoff;
use crate::lifecycle::AgentHooks;
use crate::mcp::{McpServer, McpSettings};
use crate::model::ModelRef;
use crate::model_settings::{get_default_model_settings, ModelSettings};
use crate::run_context::RunContextWrapper;
use crate::tool::FunctionTool;

/// System instructions for an agent (Python: `Agent.instructions`).
#[derive(Clone)]
pub enum Instructions {
    /// A fixed system prompt.
    Static(String),
    /// Generated per run from the context and the agent
    /// (Python: a callable `(context, agent) -> str`).
    Dynamic(DynamicInstructions),
}

impl std::fmt::Debug for Instructions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Static(s) => f.debug_tuple("Static").field(s).finish(),
            Self::Dynamic(_) => f.write_str("Dynamic(..)"),
        }
    }
}

impl From<&str> for Instructions {
    fn from(value: &str) -> Self {
        Self::Static(value.to_string())
    }
}

impl From<String> for Instructions {
    fn from(value: String) -> Self {
        Self::Static(value)
    }
}

/// Body of a dynamic instruction generator: `(context, agent) -> String`.
pub type DynamicInstructions = Arc<
    dyn Fn(RunContextWrapper, Arc<Agent>) -> Pin<Box<dyn Future<Output = String> + Send>>
        + Send
        + Sync,
>;

/// A completed function tool call handed to a custom [`ToolUseBehavior`]
/// (Python: `FunctionToolResult`, subset).
#[derive(Debug, Clone)]
pub struct FunctionToolResult {
    /// Name of the tool that ran.
    pub tool_name: String,
    /// Call id from the model.
    pub call_id: String,
    /// The tool output.
    pub output: serde_json::Value,
}

/// Decision of a custom tool-use function (Python: `ToolsToFinalOutputResult`).
#[derive(Debug, Clone)]
pub struct ToolsToFinalOutputResult {
    /// Whether the run ends with `final_output`.
    pub is_final_output: bool,
    /// The final output when `is_final_output` is set.
    pub final_output: Option<serde_json::Value>,
}

impl ToolsToFinalOutputResult {
    /// Keep going: feed the tool results back to the model.
    pub fn run_llm_again() -> Self {
        Self {
            is_final_output: false,
            final_output: None,
        }
    }

    /// End the run with `output`.
    pub fn final_output(output: serde_json::Value) -> Self {
        Self {
            is_final_output: true,
            final_output: Some(output),
        }
    }
}

/// Custom rule deciding whether tool results are final
/// (Python: `ToolsToFinalOutputFunction`, synchronous form).
pub type ToolsToFinalOutputFn = Arc<
    dyn Fn(&RunContextWrapper, &[FunctionToolResult]) -> ToolsToFinalOutputResult + Send + Sync,
>;

/// How tool results affect the run loop (Python: `tool_use_behavior`).
#[derive(Clone, Default)]
pub enum ToolUseBehavior {
    /// Feed tool results back to the LLM (default).
    #[default]
    RunLlmAgain,
    /// Stop after the first tool and use its output as final_output.
    StopOnFirstTool,
    /// Stop when any of the named tools is called (Python: `{"stop_at_tool_names": [..]}`).
    StopAtTools {
        /// Tool names that finalize the run.
        names: Vec<String>,
    },
    /// Decide with a custom function over the turn's tool results.
    Custom(ToolsToFinalOutputFn),
}

impl std::fmt::Debug for ToolUseBehavior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RunLlmAgain => f.write_str("RunLlmAgain"),
            Self::StopOnFirstTool => f.write_str("StopOnFirstTool"),
            Self::StopAtTools { names } => {
                f.debug_struct("StopAtTools").field("names", names).finish()
            }
            Self::Custom(_) => f.write_str("Custom(..)"),
        }
    }
}

/// An agent configuration (Python: `Agent`).
#[derive(Clone)]
pub struct Agent {
    /// Display / identity name.
    pub name: String,
    /// System instructions (static or generated per run).
    pub instructions: Option<Instructions>,
    /// Description used when this agent is a handoff target.
    pub handoff_description: Option<String>,
    /// Function tools.
    pub tools: Vec<FunctionTool>,
    /// Handoffs to other agents.
    pub handoffs: Vec<Handoff>,
    /// Which model to use (Python: `Agent.model`, `str | Model | None`).
    ///
    /// One field for both cases: a ready instance, or a name a
    /// [`ModelProvider`](crate::model::ModelProvider) resolves. Python expresses the same union
    /// with a single field too; Rust spells it as [`ModelRef`].
    pub model: Option<ModelRef>,
    /// Model settings.
    pub model_settings: ModelSettings,
    /// Tool use behavior.
    pub tool_use_behavior: ToolUseBehavior,
    /// Reset tool_choice after a tool turn (Python default: true).
    pub reset_tool_choice: bool,
    /// Structured output schema (Python: `Agent.output_type`).
    ///
    /// When set and not plain text, the model is constrained to the schema and the run's
    /// `final_output` is the validated JSON value.
    pub output_type: Option<Arc<dyn AgentOutputSchemaBase>>,
    /// Checks run against the run input (Python: `Agent.input_guardrails`).
    pub input_guardrails: Vec<InputGuardrail>,
    /// Checks run against the final output (Python: `Agent.output_guardrails`).
    pub output_guardrails: Vec<OutputGuardrail>,
    /// Lifecycle hooks scoped to this agent (Python: `Agent.hooks`).
    pub hooks: Option<Arc<dyn AgentHooks>>,
    /// MCP servers whose tools the agent can call (Python: `Agent.mcp_servers`).
    pub mcp_servers: Vec<Arc<dyn McpServer>>,
    /// How MCP tools become function tools (Python: `Agent.mcp_config`).
    pub mcp_settings: McpSettings,
    /// Mounted [`Capability`] bundles (Rust-only); add with [`Agent::capability`].
    capabilities: Vec<MountedCapability>,
}

impl std::fmt::Debug for Agent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Agent")
            .field("name", &self.name)
            .field("instructions", &self.instructions)
            .field("handoff_description", &self.handoff_description)
            .field("tools", &self.tools)
            .field("handoffs", &self.handoffs)
            .field("model", &self.model)
            .field("model_settings", &self.model_settings)
            .field("tool_use_behavior", &self.tool_use_behavior)
            .field("reset_tool_choice", &self.reset_tool_choice)
            .field("mcp_servers", &self.mcp_servers)
            .field("capabilities", &self.capabilities)
            .finish()
    }
}

impl Agent {
    /// Create an agent with a name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            instructions: None,
            handoff_description: None,
            tools: Vec::new(),
            handoffs: Vec::new(),
            model: None,
            model_settings: get_default_model_settings(),
            tool_use_behavior: ToolUseBehavior::default(),
            reset_tool_choice: true,
            output_type: None,
            input_guardrails: Vec::new(),
            output_guardrails: Vec::new(),
            hooks: None,
            mcp_servers: Vec::new(),
            mcp_settings: McpSettings::default(),
            capabilities: Vec::new(),
        }
    }

    /// MCP servers whose tools this agent can call. Each turn lists their tools again.
    pub fn mcp_servers(mut self, servers: Vec<Arc<dyn McpServer>>) -> Self {
        self.mcp_servers = servers;
        self
    }

    /// Settings for converting MCP tools.
    pub fn mcp_settings(mut self, config: McpSettings) -> Self {
        self.mcp_settings = config;
        self
    }

    /// Set instructions.
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(Instructions::Static(instructions.into()));
        self
    }

    /// Generate instructions from the run context (Python: a callable `instructions`).
    pub fn dynamic_instructions<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn(RunContextWrapper, Arc<Agent>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = String> + Send + 'static,
    {
        let f = Arc::new(f);
        self.instructions = Some(Instructions::Dynamic(Arc::new(move |ctx, agent| {
            let f = Arc::clone(&f);
            Box::pin(async move { f(ctx, agent).await })
        })));
        self
    }

    /// Resolve the system prompt for a run.
    ///
    /// Mounted capabilities append their instruction paragraphs, separated by a blank line.
    pub async fn resolve_instructions(
        self: &Arc<Self>,
        context: &RunContextWrapper,
    ) -> Option<String> {
        let own = match &self.instructions {
            Some(Instructions::Static(s)) => Some(s.clone()),
            Some(Instructions::Dynamic(f)) => Some(f(context.clone(), Arc::clone(self)).await),
            None => None,
        };
        let extra = self.capability_instructions(context);
        if extra.is_empty() {
            return own;
        }
        let mut out = own.unwrap_or_default();
        for paragraph in extra {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(&paragraph);
        }
        Some(out)
    }

    /// Set input guardrails.
    pub fn input_guardrails(mut self, guardrails: Vec<InputGuardrail>) -> Self {
        self.input_guardrails = guardrails;
        self
    }

    /// Set output guardrails.
    pub fn output_guardrails(mut self, guardrails: Vec<OutputGuardrail>) -> Self {
        self.output_guardrails = guardrails;
        self
    }

    /// Attach lifecycle hooks for this agent.
    pub fn hooks(mut self, hooks: Arc<dyn AgentHooks>) -> Self {
        self.hooks = Some(hooks);
        self
    }

    /// Set handoff description.
    pub fn handoff_description(mut self, description: impl Into<String>) -> Self {
        self.handoff_description = Some(description.into());
        self
    }

    /// Set tools.
    pub fn tools(mut self, tools: Vec<FunctionTool>) -> Self {
        self.tools = tools;
        self
    }

    /// Set handoffs.
    pub fn handoffs(mut self, handoffs: Vec<Handoff>) -> Self {
        self.handoffs = handoffs;
        self
    }

    /// Set the model: a ready instance (`Arc<dyn Model>`) or a name a provider resolves
    /// (`&str` / `String`).
    ///
    /// ```no_run
    /// # use opai_agents_core::Agent;
    /// # fn build(instance: std::sync::Arc<dyn opai_agents_core::Model>) {
    /// Agent::new("a").model(instance);      // an instance
    /// Agent::new("a").model("gpt-4.1-mini"); // a name, via the run's provider
    /// # }
    /// ```
    pub fn model(mut self, model: impl Into<ModelRef>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Set model settings.
    pub fn model_settings(mut self, settings: ModelSettings) -> Self {
        self.model_settings = settings;
        self
    }

    /// Set tool use behavior.
    pub fn tool_use_behavior(mut self, behavior: ToolUseBehavior) -> Self {
        self.tool_use_behavior = behavior;
        self
    }

    /// Declare a structured output schema (Python: `Agent.output_type`).
    pub fn output_type(mut self, schema: Arc<dyn AgentOutputSchemaBase>) -> Self {
        self.output_type = Some(schema);
        self
    }

    /// Structured output schema for this agent, when declared.
    pub fn output_schema(&self) -> Option<&dyn AgentOutputSchemaBase> {
        self.output_type.as_deref()
    }

    /// Enabled tools for this turn (evaluates each tool's `is_enabled`): the agent's own, then
    /// those of its capabilities. A deferred capability's tools count once it is loaded, and
    /// `load_capability` is offered while any deferred capability is still unloaded.
    pub async fn enabled_tools(self: &Arc<Self>, context: &RunContextWrapper) -> Vec<FunctionTool> {
        let mut out = Vec::new();
        for tool in self.visible_local_tools(context) {
            if tool.is_enabled.resolve(context, self).await {
                out.push(tool.clone());
            }
        }
        out.extend(self.load_capability_tool(context));
        out
    }

    /// Every function tool for this turn: the enabled local tools, then those of the MCP
    /// servers (Python: `Agent.get_all_tools`).
    pub async fn all_function_tools(
        self: &Arc<Self>,
        context: &RunContextWrapper,
    ) -> Result<Vec<FunctionTool>, AgentsError> {
        let mut tools = self.enabled_tools(context).await;
        if !self.mcp_servers.is_empty() {
            tools.extend(
                crate::mcp::mcp_function_tools(
                    &self.mcp_servers,
                    &self.mcp_settings,
                    context,
                    self,
                )
                .await?,
            );
        }
        Ok(tools)
    }

    /// Enabled handoffs for this turn (evaluates each handoff's `is_enabled`).
    pub async fn enabled_handoffs(self: &Arc<Self>, context: &RunContextWrapper) -> Vec<Handoff> {
        let mut out = Vec::new();
        for h in &self.handoffs {
            if h.is_enabled.resolve(context, self).await {
                out.push(h.clone());
            }
        }
        out
    }
}
