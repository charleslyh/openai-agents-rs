//! Tool interceptor: wrap a tool's invocation to rewrite its call or its result
//! (Rust-only; Python has no equivalent — the closest are `tool_input_guardrails` /
//! `tool_output_guardrails`, which only ever *replace* a call with a message or *reject* a
//! result, never arbitrarily transform the call).
//!
//! [`RunHooks`](crate::lifecycle::RunHooks) and [`AgentHooks`](crate::lifecycle::AgentHooks) are
//! read-only observers: they cannot change what runs. A [`ToolInterceptor`] sits *around* the
//! call instead (auth, rate limiting, audit logging, caching), and can skip the inner tool
//! entirely (returning a cached [`ToolOutput`] without calling `next`).
//!
//! One interceptor per tool. To combine several concerns, compose them inside the one
//! implementation — call `next` there more than once, or branch — rather than expecting the SDK
//! to nest them.
//!
//! ```
//! use std::sync::Arc;
//! use async_trait::async_trait;
//! use opai_agents_core::error::AgentsError;
//! use opai_agents_core::run_context::ToolContext;
//! use opai_agents_core::tool::{FunctionTool, ToolOutput};
//! use opai_agents_core::tool_interceptor::{NextTool, ToolInterceptor};
//!
//! struct CallCounter(std::sync::atomic::AtomicUsize);
//!
//! #[async_trait]
//! impl ToolInterceptor for CallCounter {
//!     async fn handle(&self, ctx: ToolContext, next: NextTool) -> Result<ToolOutput, AgentsError> {
//!         self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
//!         next(ctx).await
//!     }
//! }
//!
//! let tool = FunctionTool::constant("ping", "replies pong", "pong")
//!     .with_interceptor(CallCounter(std::sync::atomic::AtomicUsize::new(0)));
//! ```

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;

use crate::error::AgentsError;
use crate::run_context::ToolContext;
use crate::tool::{FunctionTool, ToolOutput};

/// The tool's own invocation, captured as a plain callback so [`ToolInterceptor::handle`] can call
/// it zero or more times — or not at all, to short-circuit the call (e.g. serve a cached
/// [`ToolOutput`]).
pub type NextTool = Arc<
    dyn Fn(ToolContext) -> Pin<Box<dyn Future<Output = Result<ToolOutput, AgentsError>> + Send>>
        + Send
        + Sync,
>;

/// Wraps a tool's invocation (Python has no equivalent).
///
/// Installed with [`FunctionTool::with_interceptor`]. Unlike
/// [`RunHooks`](crate::lifecycle::RunHooks), which only observes, an interceptor decides whether
/// and how often the tool body runs, and may replace its result.
#[async_trait]
pub trait ToolInterceptor: Send + Sync {
    /// Handle one call. Call `next(ctx)` to run the tool body (and read or rewrite what it
    /// returns), or return without calling it to skip the tool entirely.
    async fn handle(&self, ctx: ToolContext, next: NextTool) -> Result<ToolOutput, AgentsError>;
}

impl FunctionTool {
    /// Run `interceptor` around this tool's invocation.
    ///
    /// A tool holds one interceptor: calling this again replaces the earlier one (compose several
    /// concerns inside a single implementation instead). Wrapping always starts again from the
    /// tool's own invocation, so replacing never stacks.
    #[must_use]
    pub fn with_interceptor(mut self, interceptor: impl ToolInterceptor + 'static) -> Self {
        let interceptor = Arc::new(interceptor);
        let base = Arc::clone(&self.base_invoke_tool);
        self.on_invoke_tool = Arc::new(move |ctx, _args| {
            let interceptor = Arc::clone(&interceptor);
            let base = Arc::clone(&base);
            Box::pin(async move {
                let next: NextTool = Arc::new(move |ctx: ToolContext| {
                    let base = Arc::clone(&base);
                    let args = ctx.tool_arguments.clone();
                    Box::pin(async move { base(ctx, args).await })
                });
                interceptor.handle(ctx, next).await
            })
        });
        self
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{json, Value};

    use super::*;
    use crate::run_context::RunContextWrapper;

    struct CountingAuth {
        calls: AtomicUsize,
        allow: bool,
    }

    #[async_trait]
    impl ToolInterceptor for CountingAuth {
        async fn handle(
            &self,
            ctx: ToolContext,
            next: NextTool,
        ) -> Result<ToolOutput, AgentsError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if !self.allow {
                return Ok(ToolOutput::output(Value::String("denied".into())));
            }
            next(ctx).await
        }
    }

    fn ctx(args: &str) -> ToolContext {
        ToolContext::new("probe", "call-1", args, RunContextWrapper::default())
    }

    #[tokio::test]
    async fn the_interceptor_runs_around_the_tool_body() {
        let mw = CountingAuth {
            calls: AtomicUsize::new(0),
            allow: true,
        };
        let tool = FunctionTool::constant("probe", "d", "ok").with_interceptor(mw);
        let out = (tool.on_invoke_tool)(ctx("{}"), "{}".into()).await.unwrap();
        assert_eq!(out.value(), Some(&Value::String("ok".into())));
    }

    #[tokio::test]
    async fn the_interceptor_can_short_circuit_without_calling_next() {
        let mw = CountingAuth {
            calls: AtomicUsize::new(0),
            allow: false,
        };
        let tool = FunctionTool::constant("probe", "d", "ok").with_interceptor(mw);
        let out = (tool.on_invoke_tool)(ctx("{}"), "{}".into()).await.unwrap();
        assert_eq!(out.value(), Some(&Value::String("denied".into())));
    }

    #[tokio::test]
    async fn a_second_interceptor_replaces_the_first() {
        let order: Arc<std::sync::Mutex<Vec<&'static str>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));

        struct Tag(Arc<std::sync::Mutex<Vec<&'static str>>>, &'static str);
        #[async_trait]
        impl ToolInterceptor for Tag {
            async fn handle(
                &self,
                ctx: ToolContext,
                next: NextTool,
            ) -> Result<ToolOutput, AgentsError> {
                self.0.lock().unwrap().push(self.1);
                next(ctx).await
            }
        }

        let tool = FunctionTool::constant("probe", "d", "ok")
            .with_interceptor(Tag(Arc::clone(&order), "first"))
            .with_interceptor(Tag(Arc::clone(&order), "second"));
        let _ = (tool.on_invoke_tool)(ctx("{}"), "{}".into()).await.unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["second"]);
    }

    #[tokio::test]
    async fn the_interceptor_sees_tool_arguments_from_context() {
        struct EchoArgsAsOutput;
        #[async_trait]
        impl ToolInterceptor for EchoArgsAsOutput {
            async fn handle(
                &self,
                ctx: ToolContext,
                _next: NextTool,
            ) -> Result<ToolOutput, AgentsError> {
                Ok(ToolOutput::output(json!({ "seen": ctx.tool_arguments })))
            }
        }
        let tool = FunctionTool::constant("probe", "d", "ok").with_interceptor(EchoArgsAsOutput);
        let out = (tool.on_invoke_tool)(ctx(r#"{"a":1}"#), r#"{"a":1}"#.into())
            .await
            .unwrap();
        assert_eq!(out.value(), Some(&json!({ "seen": r#"{"a":1}"# })));
    }
}
