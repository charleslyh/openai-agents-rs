//! `#[function_tool]` attribute macro, `#[derive(ToolMeta)]` and `#[derive(Setters)]` for
//! opai-agents.

mod setters;
mod tool_meta;

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{
    parse_macro_input, punctuated::Punctuated, Attribute, DeriveInput, Expr, FnArg, ItemFn, Lit,
    Meta, Pat, ReturnType, Token, Type,
};

/// Generate chain setters from `#[setter]` field attributes.
///
/// Two modes, chosen on the struct:
///
/// - `#[setters(all)]` — every field gets a setter unless it says `#[setter(skip)]`. For a
///   settings struct where nearly every field needs one, this is one attribute instead of
///   twenty-two.
/// - no struct attribute, or `#[setters(only)]` — a field needs `#[setter]`. For a struct where
///   only a few fields are worth a chain method.
///
/// For an `Option<T>` field the setter takes `impl Into<Option<T>>`, so `.temperature(0.2)`,
/// `.temperature(Some(0.2))` and `.temperature(None)` all work; for any other field it takes the
/// field's own type. An `Option<String>` field therefore does not take a `&str` literal
/// (`Option<String>: From<&str>` does not exist): write `.name("x".to_string())`, or mark the
/// field `#[setter(into)]` to take `impl Into<T>` instead (trading the ability to clear it through
/// this setter for accepting a bare `&str`).
///
/// ```ignore
/// #[derive(Setters)]
/// #[setters(all)]
/// struct ModelSettings {
///     /// Sampling temperature.
///     pub temperature: Option<f32>,
///     /// No setter: derived from the other fields.
///     #[setter(skip)]
///     pub resolved: bool,
/// }
///
/// #[derive(Setters)]
/// #[setters(all)]
/// struct TracingOptions {
///     /// `.workflow_name("x")` works directly; `.workflow_name(None)` does not compile.
///     #[setter(into)]
///     pub workflow_name: Option<String>,
/// }
/// ```
///
/// `#[setter(name = "..")]` renames one setter; combine as `#[setter(into, name = "..")]`.
///
/// Three more options change how the argument reaches the field, and are mutually exclusive:
/// `#[setter(exact)]` takes the field's type as written — the only form that keeps unsizing
/// coercion working for `Option<Arc<dyn Trait>>`; `#[setter(some)]` takes the inner `T` of an
/// `Option<T>` and stores `Some(v)`, giving the short call shape `.hooks(hub.recorder(..))`;
/// `#[setter(push)]` takes one element of a `Vec<E>` and appends it.
///
/// Unknown options are compile errors. The field's doc comment is copied onto the generated
/// method.
#[proc_macro_derive(Setters, attributes(setter, setters))]
pub fn derive_setters(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    setters::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Declare a tool's name, description and policy on the tool type.
///
/// The counterpart of `#[function_tool]` for a tool that is a type rather than a function, so it
/// can hold state. The tool type carries the identity (`#[tool(..)]`, and its doc comment as the
/// description); a separate `Args` struct carries the parameters, whose field doc comments become
/// the schema descriptions the model reads. Implement `TypedTool` for the body, then build the
/// tool with `FunctionTool::from_typed(tool)`.
///
/// ```ignore
/// #[derive(Deserialize, JsonSchema)]
/// struct RefundArgs {
///     /// Order to refund.
///     order_id: String,
/// }
///
/// /// Refund an order, whole or in part.
/// #[derive(ToolMeta)]
/// #[tool(name = "refund_order", timeout = 5, requires(Payments),
///        needs_approval_if = is_large, on_failure = "The refund was not made: {error}")]
/// struct RefundTool { /* state */ }
/// ```
///
/// Options: `name` (required), `description` (default: the type's doc comment), `needs_approval`,
/// `needs_approval_if = path` (a `fn(&<Self as TypedTool>::Args) -> bool` run on the parsed
/// arguments of each call),
/// `timeout` (seconds), `on_failure` (a format string with `{error}`, shown to the model instead of
/// the default text) and `requires(TypeA, TypeB)` (types the run must supply). Unknown options are
/// compile errors.
#[proc_macro_derive(ToolMeta, attributes(tool))]
pub fn derive_tool_meta(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    tool_meta::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Turn an async/sync function into an `opai_agents::FunctionTool` constructor.
///
/// The function's parameters are collected into a hidden arguments struct that derives
/// `serde::Deserialize` and `schemars::JsonSchema`, so nested types, `Vec<T>`, `Option<T>`
/// and user structs all produce a complete JSON Schema. The schema is then normalized with
/// `opai_agents::strict_schema::ensure_strict_json_schema`, matching the Python SDK's
/// `ensure_strict_json_schema`.
///
/// ```ignore
/// /// Add two numbers.
/// #[function_tool]
/// async fn add(a: i64, b: i64) -> i64 { a + b }
///
/// let tool = add(); // -> FunctionTool
/// ```
///
/// Supported options: `name`, `description` (default: the function's doc comment, which is
/// required when it is not given), `needs_approval` (alias `needs_resolution`) and `timeout`
/// (seconds, e.g. `timeout = 5`). Unknown options are compile errors.
#[proc_macro_attribute]
pub fn function_tool(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr with Punctuated::<Meta, Token![,]>::parse_terminated);
    let opts = match ToolAttrs::parse(args) {
        Ok(opts) => opts,
        Err(err) => return err.to_compile_error().into(),
    };
    let ToolAttrs {
        name: name_override,
        description: description_override,
        needs_resolution,
        timeout_seconds,
    } = opts;

    let input_fn = parse_macro_input!(item as ItemFn);
    let vis = &input_fn.vis;
    let sig = &input_fn.sig;
    let is_async = sig.asyncness.is_some();
    let fn_ident = &sig.ident;
    let impl_ident = format_ident!("{fn_ident}_impl");
    // The hidden arguments struct, named `{func_name}_args` as in Python.
    let args_ident = format_ident!("{fn_ident}_args");
    let tool_name = name_override.unwrap_or_else(|| fn_ident.to_string());

    // The description is `description = "..."`, else the function's doc comment (Python:
    // docstring), every line of it. A tool the model cannot tell apart from the others is chosen
    // badly, so having neither is a compile error, as it is for `#[derive(ToolMeta)]`.
    let doc_attrs: Vec<&Attribute> = input_fn
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("doc"))
        .collect();
    let Some(tool_description) = description_override.or_else(|| doc_text(&input_fn.attrs)) else {
        return syn::Error::new_spanned(
            &input_fn.sig.ident,
            "the tool has no description: write a doc comment on the function or \
             `#[function_tool(description = \"...\")]`",
        )
        .to_compile_error()
        .into();
    };

    // Split parameters into an optional leading context parameter and the data parameters
    // that become the tool's JSON Schema properties.
    let mut takes_context = false;
    let mut fields = Vec::new();
    let mut field_names = Vec::new();

    for (index, arg) in sig.inputs.iter().enumerate() {
        let FnArg::Typed(pat_ty) = arg else {
            return syn::Error::new_spanned(arg, "function_tool does not support `self` methods")
                .to_compile_error()
                .into();
        };

        if is_context_type(&pat_ty.ty) {
            if index != 0 {
                return syn::Error::new_spanned(
                    &pat_ty.ty,
                    "RunContextWrapper/ToolContext param found at non-first position",
                )
                .to_compile_error()
                .into();
            }
            if matches!(*pat_ty.ty, Type::Reference(_)) {
                return syn::Error::new_spanned(
                    &pat_ty.ty,
                    "function_tool context param must be owned, not a reference; use `ToolContext`",
                )
                .to_compile_error()
                .into();
            }
            takes_context = true;
            continue;
        }

        let Pat::Ident(pat_ident) = &*pat_ty.pat else {
            return syn::Error::new_spanned(
                &pat_ty.pat,
                "function_tool only supports plain ident params",
            )
            .to_compile_error()
            .into();
        };

        if let Type::Reference(r) = &*pat_ty.ty {
            return syn::Error::new_spanned(
                r,
                format!(
                    "function_tool param `{}` is a reference type; use an owned type such as `String`",
                    pat_ident.ident
                ),
            )
            .to_compile_error()
            .into();
        }

        let pname = &pat_ident.ident;
        let pty = &*pat_ty.ty;
        let description = param_doc(&pat_ty.attrs);
        let description_attr = description.map(|d| quote! { #[schemars(description = #d)] });

        fields.push(quote! {
            #description_attr
            #pname: #pty
        });
        field_names.push(pname.clone());
    }

    let call = {
        let ctx_arg = if takes_context {
            quote! { __ctx, }
        } else {
            quote! {}
        };
        let body = if is_async {
            quote! { #impl_ident(#ctx_arg #(#field_names),*).await }
        } else {
            quote! { #impl_ident(#ctx_arg #(#field_names),*) }
        };
        body
    };

    let destructured = if field_names.is_empty() {
        quote! {}
    } else {
        quote! { let #args_ident { #(#field_names),* } = __parsed; }
    };

    let ctx_pat = if takes_context {
        quote! { __ctx }
    } else {
        quote! { _ctx }
    };

    let mut impl_fn = input_fn.clone();
    impl_fn.sig.ident = impl_ident.clone();
    impl_fn.vis = syn::Visibility::Inherited;
    // The doc comment belongs on the generated constructor, not on the hidden impl.
    impl_fn.attrs.retain(|a| !a.path().is_ident("doc"));

    let returns_unit = matches!(sig.output, ReturnType::Default);
    let result_to_value = if returns_unit {
        quote! { Ok(opai_agents::serde_json::Value::Null) }
    } else {
        quote! {
            Ok(opai_agents::serde_json::to_value(__out)
                .map_err(|e| opai_agents::AgentsError::tool_with_source("could not serialize tool output", e))?)
        }
    };

    let timeout_call = match timeout_seconds {
        Some(seconds) => quote! { .timeout(#seconds) },
        None => quote! {},
    };

    let expanded = quote! {
        #impl_fn

        #(#doc_attrs)*
        #vis fn #fn_ident() -> opai_agents::FunctionTool {
            #[derive(opai_agents::serde::Deserialize, opai_agents::schemars::JsonSchema)]
            #[serde(crate = "opai_agents::serde")]
            #[schemars(crate = "opai_agents::schemars")]
            #[allow(non_camel_case_types, dead_code)]
            struct #args_ident {
                #(#fields),*
            }

            // The same schema every typed constructor advertises: strict, without the type's
            // `title`/`description`, without unused `$defs`.
            let __schema = opai_agents::FunctionTool::parameters_schema::<#args_ident>(#tool_name)
                .unwrap_or_else(|e| panic!("function_tool `{}`: {e}", #tool_name));

            opai_agents::FunctionTool::new(
                #tool_name,
                #tool_description,
                __schema,
                move |#ctx_pat, args| {
                    async move {
                        let __parsed: #args_ident = opai_agents::serde_json::from_str(&args).map_err(|e| {
                            opai_agents::AgentsError::tool_with_source(
                                format!("invalid arguments for tool `{}`", #tool_name),
                                e,
                            )
                        })?;
                        #destructured
                        let __out = #call;
                        #result_to_value
                    }
                },
            )
            .needs_resolution(#needs_resolution)
            #timeout_call
        }
    };

    TokenStream::from(expanded)
}

/// Options accepted by `#[function_tool(...)]`.
///
/// Anything outside this list is a compile error: an option that is accepted but ignored (for
/// example a misspelt `timeout`) would silently run the tool without the limit the author asked for.
#[derive(Default)]
struct ToolAttrs {
    name: Option<String>,
    description: Option<String>,
    needs_resolution: bool,
    timeout_seconds: Option<f64>,
}

const SUPPORTED_OPTIONS: &str =
    "`name`, `description`, `needs_approval` (alias `needs_resolution`), `timeout`";

impl ToolAttrs {
    fn parse(args: Punctuated<Meta, Token![,]>) -> syn::Result<Self> {
        let mut out = Self::default();
        for meta in args {
            match &meta {
                Meta::NameValue(nv) if nv.path.is_ident("name") => {
                    out.name = Some(expect_str(&nv.value, "name")?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("description") => {
                    out.description = Some(expect_str(&nv.value, "description")?);
                }
                Meta::NameValue(nv)
                    if nv.path.is_ident("needs_resolution")
                        || nv.path.is_ident("needs_approval") =>
                {
                    out.needs_resolution = lit_bool(&nv.value).ok_or_else(|| {
                        syn::Error::new_spanned(&nv.value, "expected `true` or `false`")
                    })?;
                }
                Meta::Path(p) if p.is_ident("needs_resolution") || p.is_ident("needs_approval") => {
                    out.needs_resolution = true;
                }
                Meta::NameValue(nv) if nv.path.is_ident("timeout") => {
                    out.timeout_seconds = Some(expect_seconds(&nv.value)?);
                }
                other => {
                    return Err(syn::Error::new_spanned(
                        other,
                        format!(
                            "unsupported `function_tool` option; supported options: {SUPPORTED_OPTIONS}"
                        ),
                    ));
                }
            }
        }
        Ok(out)
    }
}

fn expect_str(expr: &Expr, option: &str) -> syn::Result<String> {
    lit_str(expr).ok_or_else(|| {
        syn::Error::new_spanned(expr, format!("`{option}` expects a string literal"))
    })
}

/// A positive, finite number of seconds written as an integer or float literal.
fn expect_seconds(expr: &Expr) -> syn::Result<f64> {
    let parsed = match expr {
        Expr::Lit(el) => match &el.lit {
            Lit::Int(i) => i.base10_parse::<f64>().ok(),
            Lit::Float(f) => f.base10_parse::<f64>().ok(),
            _ => None,
        },
        _ => None,
    };
    match parsed {
        Some(seconds) if seconds.is_finite() && seconds > 0.0 => Ok(seconds),
        _ => Err(syn::Error::new_spanned(
            expr,
            "`timeout` expects a positive number of seconds, e.g. `timeout = 5` or `timeout = 2.5`",
        )),
    }
}

/// Whether a parameter type is a run/tool context that the SDK injects.
fn is_context_type(ty: &Type) -> bool {
    let inner = match ty {
        Type::Reference(r) => &*r.elem,
        other => other,
    };
    let Type::Path(p) = inner else {
        return false;
    };
    matches!(
        p.path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .as_deref(),
        Some("ToolContext" | "RunContextWrapper")
    )
}

/// Doc comment attached to a parameter, if any.
fn param_doc(attrs: &[Attribute]) -> Option<String> {
    doc_text(attrs)
}

/// All lines of the doc comment in `attrs`, trimmed and joined with spaces; `None` when empty.
fn doc_text(attrs: &[Attribute]) -> Option<String> {
    let text = attrs
        .iter()
        .filter(|a| a.path().is_ident("doc"))
        .filter_map(|a| match &a.meta {
            Meta::NameValue(nv) => lit_str(&nv.value),
            _ => None,
        })
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn lit_str(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Lit(el) => match &el.lit {
            Lit::Str(s) => Some(s.value()),
            _ => None,
        },
        _ => None,
    }
}

fn lit_bool(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Lit(el) => match &el.lit {
            Lit::Bool(b) => Some(b.value()),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(src: &str) -> syn::Result<ToolAttrs> {
        let args =
            syn::parse::Parser::parse_str(Punctuated::<Meta, Token![,]>::parse_terminated, src)?;
        ToolAttrs::parse(args)
    }

    #[test]
    fn known_options_are_read() {
        let a = parse(r#"name = "n", description = "d", needs_approval, timeout = 2.5"#).unwrap();
        assert_eq!(a.name.as_deref(), Some("n"));
        assert_eq!(a.description.as_deref(), Some("d"));
        assert!(a.needs_resolution);
        assert_eq!(a.timeout_seconds, Some(2.5));
        assert_eq!(parse("timeout = 5").unwrap().timeout_seconds, Some(5.0));
    }

    #[test]
    fn unknown_options_are_errors_not_silently_ignored() {
        let err = parse("timeut = 5").err().expect("typo must fail");
        assert!(err.to_string().contains("unsupported"));
        assert!(parse("retries").is_err());
    }

    #[test]
    fn a_doc_comment_of_several_lines_is_one_description() {
        let item: syn::ItemFn = syn::parse_quote! {
            /// Add two numbers.
            ///
            /// Returns the sum.
            fn add() {}
        };
        assert_eq!(
            doc_text(&item.attrs).as_deref(),
            Some("Add two numbers. Returns the sum.")
        );
        let bare: syn::ItemFn = syn::parse_quote! { fn add() {} };
        assert_eq!(doc_text(&bare.attrs), None);
    }

    #[test]
    fn bad_values_are_errors() {
        assert!(parse("timeout = 0").is_err());
        assert!(parse("timeout = -1.0").is_err());
        assert!(parse(r#"timeout = "5""#).is_err());
        assert!(parse("name = 3").is_err());
        assert!(parse(r#"needs_approval = "yes""#).is_err());
    }
}
