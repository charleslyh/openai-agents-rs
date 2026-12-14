//! `#[derive(Setters)]`: chain setters generated from `#[setter]` field attributes.
//!
//! A field and its setter stay in one place. Writing the pair by hand — or listing the field a
//! second time in a `setters! { .. }` block — makes adding a field a two-site edit that the
//! compiler cannot check.
//!
//! Two modes, chosen on the struct:
//!
//! ```ignore
//! // Blacklist: every field gets a setter unless it opts out. For a settings struct whose
//! // fields almost all need one, this is one attribute instead of twenty-two.
//! #[derive(Setters)]
//! #[setters(all)]
//! struct ModelSettings {
//!     /// Sampling temperature.
//!     pub temperature: Option<f32>,
//!     /// Derived from the other fields; no setter.
//!     #[setter(skip)]
//!     pub resolved: bool,
//! }
//!
//! // Whitelist: a field needs `#[setter]` to get one. For a struct where only a few fields are
//! // worth a chain method, this keeps the intent visible field by field.
//! #[derive(Setters)]
//! struct ToolOptions {
//!     #[setter]
//!     pub max_concurrency: Option<usize>,
//!     pub not_found_behavior: ToolNotFoundBehavior,
//! }
//! ```
//!
//! For an `Option<T>` field the setter takes `impl Into<Option<T>>` and stores `value.into()`.
//! One signature accepts a bare `T` (wrapped in `Some`), an explicit `Some(v)`, and `None` to
//! clear the field: `Option<T>: From<T>` supplies the first, and a bare `None` infers to
//! `Option<T>` from the bound. Taking `T` outright would lose the ability to clear a field, which
//! merge semantics need to express "this layer overrides with nothing".
//!
//! Two consequences of that signature, both measured rather than assumed:
//!
//! - A field of type `Option<String>` does not take a `&str` literal, because
//!   `Option<String>: From<&str>` does not exist (only `From<String>`). Write `.name("x".into())`
//!   as `.name("x".to_string())`, or mark the field `#[setter(into)]` (below) if that field is
//!   always meant to carry a value and is never cleared through this setter.
//! - `.name(Default::default())` is `E0283`, because both `String` and `Option<String>` satisfy
//!   the bound and `Default`. Naming the type fixes it: `.name(String::default())`.
//!
//! Field attributes:
//!
//! - `#[setter]` — in `only` mode, generate a setter named after the field. Redundant but allowed
//!   in `all` mode.
//! - `#[setter(name = "with_retry")]` — generate it under a different name.
//! - `#[setter(into)]` — on an `Option<T>` field, take `impl Into<T>` instead of
//!   `impl Into<Option<T>>`, wrapping the result in `Some`. Trades the ability to clear the field
//!   through this setter (there is no `.name(None)`) for accepting anything `T` converts from —
//!   `#[setter(into)] pub workflow_name: Option<String>` takes a bare `&str` literal
//!   (`.workflow_name("x")`), which the default form cannot (see above). Use this when a field is
//!   set once and not meant to be cleared through the chain (the field is still `pub`, so
//!   `options.workflow_name = None` still works). Combine with `name` as
//!   `#[setter(into, name = "..")]`.
//! - `#[setter(skip)]` — do not generate one.
//! - `#[setter(exact)]` — take the field's type exactly as written. The only form that keeps
//!   unsizing coercion (`Arc<Concrete>` -> `Arc<dyn Trait>`) working, because a generic parameter
//!   is not a coercion site; `.session(Some(Arc::new(..)))` and `.session(None)` both work.
//! - `#[setter(some)]` — on `Option<T>`, take `T` itself (a concrete type, so coercion survives)
//!   and store `Some(v)`: `.hooks(hub.recorder(..))`. Clearing is field assignment.
//! - `#[setter(push)]` — on `Vec<E>`, take one `E` and append it. Replacing the whole vector is
//!   field assignment.
//!
//! `into`, `exact`, `some` and `push` are mutually exclusive: they all describe how the argument
//! reaches the field, so naming two is a contradiction rather than a preference.
//!
//! Unknown arguments are compile errors, matching `#[tool(..)]` in this crate.
//!
//! The field's doc comment is copied onto the method: `core` denies `missing_docs`, and a setter
//! without the field's explanation documents less than no setter at all.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Attribute, Data, DeriveInput, Error, Fields, Lit, Meta, Type};

/// How a generated setter passes its argument to the field.
#[derive(Clone, Copy, PartialEq)]
enum Style {
    /// The default. `Option<T>` takes `impl Into<Option<T>>` (bare value, `Some(v)`, `None`);
    /// any other type takes its own type.
    Assign,
    /// `#[setter(into)]`: `Option<T>` takes `impl Into<T>` and stores `Some(value)`. Accepts
    /// anything `T` converts from (a bare `&str` for `Option<String>`), but cannot clear.
    Into,
    /// `#[setter(exact)]`: the parameter is the field's type exactly as written, stored as
    /// given. Needed for `Option<Arc<dyn Trait>>`: an `impl Into<..>` parameter is a generic
    /// position, which disables the compiler's unsizing coercion, so `.session(Arc::new(..))`
    /// stops compiling and every caller would need `as Arc<dyn Session>`. With the exact type
    /// the coercion happens at the argument as before, and `None` still clears.
    Exact,
    /// `#[setter(some)]`: the parameter is the `T` of an `Option<T>` field, stored as `Some(v)`.
    /// Same coercion advantage as `Exact` (the parameter is a concrete type, not a generic one)
    /// with the shorter call shape `.hooks(hub.recorder(..))`; the price is that `None` cannot be
    /// passed through this method. Clearing is still possible by assigning the field.
    Some,
    /// `#[setter(push)]`: the field is a `Vec<E>`; the parameter is `E` and the setter appends
    /// one. The whole vector is still replaced by assigning the field.
    Push,
}

/// What one field asked for.
enum FieldMode {
    /// `#[setter]` with any combination of `name`, `into`, `exact`, `push`.
    Named {
        /// Method name; empty means "same as the field".
        name: String,
        /// How the argument reaches the field.
        style: Style,
    },
    /// `#[setter(skip)]`.
    Skip,
}

/// The single generic argument of a one-parameter generic type, or `None` when the written type
/// is not that type.
///
/// Matches by the last path segment, so both `Option<T>` and `std::option::Option<T>` work. A type
/// alias is not recognised — the macro sees the type as written — so such a field falls back to
/// taking its own type. That still compiles; it only loses the `Some`/`None` convenience.
fn single_arg<'a>(ty: &'a Type, name: &str) -> Option<&'a Type> {
    let Type::Path(path) = ty else { return None };
    let segment = path.path.segments.last()?;
    if segment.ident != name {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &segment.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    match args.args.first()? {
        syn::GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

/// The `T` of `Option<T>`, or `None` when the written type is not `Option`.
fn inner_option(ty: &Type) -> Option<&Type> {
    single_arg(ty, "Option")
}

/// The `E` of `Vec<E>`, or `None` when the written type is not `Vec`.
fn inner_vec(ty: &Type) -> Option<&Type> {
    single_arg(ty, "Vec")
}

/// Which fields get a setter when the field itself says nothing.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// `#[setters(only)]` (the default): a field needs `#[setter]` to get one. For a struct where
    /// only a few fields are worth a chain method, this keeps the intent visible field by field.
    Only,
    /// `#[setters(all)]`: every field gets one unless it says `#[setter(skip)]`. For a settings
    /// struct whose fields almost all need a setter, this is the difference between one attribute
    /// and twenty-two.
    All,
}

/// Read the struct-level `#[setters(..)]` attribute.
///
/// Absent means `Mode::Only`. Repeating the attribute, or naming both modes, is an error rather
/// than "last one wins": either would hide a mistake in the declaration.
fn struct_mode(attrs: &[Attribute]) -> syn::Result<Mode> {
    let mut mode: Option<Mode> = None;
    for attr in attrs {
        if !attr.path().is_ident("setters") {
            continue;
        }
        if mode.is_some() {
            return Err(Error::new_spanned(
                attr,
                "duplicate `#[setters(..)]`: the struct takes at most one",
            ));
        }
        // A bare `#[setters]` has empty tokens and would be silently a no-op, so reject it.
        if matches!(attr.meta, Meta::Path(_)) {
            return Err(Error::new_spanned(
                attr,
                "`#[setters]` needs a mode: `#[setters(all)]` or `#[setters(only)]`",
            ));
        }
        let mut chosen: Option<Mode> = None;
        attr.parse_nested_meta(|meta| {
            let next = if meta.path.is_ident("all") {
                Mode::All
            } else if meta.path.is_ident("only") {
                Mode::Only
            } else {
                return Err(meta.error("unknown `#[setters(..)]` mode: expected `all` or `only`"));
            };
            if chosen.replace(next).is_some() {
                return Err(meta.error("`#[setters(..)]` takes exactly one mode"));
            }
            Ok(())
        })?;
        mode = chosen;
    }
    Ok(mode.unwrap_or(Mode::Only))
}

/// Read `#[setter]` off one field.
///
/// Two `#[setter]` attributes on one field are rejected rather than merged: the intent is
/// ambiguous and guessing would hide a mistake.
fn field_mode(attrs: &[Attribute]) -> syn::Result<Option<FieldMode>> {
    let mut found: Option<Option<FieldMode>> = None;
    for attr in attrs {
        if !attr.path().is_ident("setter") {
            continue;
        }
        if found.is_some() {
            return Err(Error::new_spanned(
                attr,
                "duplicate `#[setter]`: a field takes at most one",
            ));
        }
        // A bare `#[setter]` has empty tokens, so `parse_nested_meta` would never run.
        if matches!(attr.meta, Meta::Path(_)) {
            found = Some(Some(FieldMode::Named {
                name: String::new(),
                style: Style::Assign,
            }));
            continue;
        }
        let mut name: Option<String> = None;
        let mut skip = false;
        let mut style: Option<Style> = None;
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                skip = true;
                return Ok(());
            }
            let picked = if meta.path.is_ident("into") {
                Style::Into
            } else if meta.path.is_ident("exact") {
                Style::Exact
            } else if meta.path.is_ident("some") {
                Style::Some
            } else if meta.path.is_ident("push") {
                Style::Push
            } else if meta.path.is_ident("name") {
                let lit: Lit = meta.value()?.parse()?;
                let Lit::Str(text) = lit else {
                    return Err(Error::new_spanned(lit, "`name` takes a string literal"));
                };
                name = Some(text.value());
                return Ok(());
            } else {
                return Err(meta.error(
                    "unknown `#[setter(..)]` option: expected `name = \"..\"`, `into`, `exact`, \
                     `some`, `push` or `skip`",
                ));
            };
            // `into`, `exact` and `push` describe one thing -- how the argument reaches the
            // field -- so naming two of them is a contradiction, not a preference.
            if style.replace(picked).is_some() {
                return Err(meta.error(
                    "`into`, `exact`, `some` and `push` are mutually exclusive: pick at most one",
                ));
            }
            Ok(())
        })?;
        if skip {
            if name.is_some() || style.is_some() {
                return Err(Error::new_spanned(
                    attr,
                    "`skip` cannot be combined with `name`, `into`, `exact`, `some` or `push`",
                ));
            }
            found = Some(Some(FieldMode::Skip));
        } else {
            found = Some(Some(FieldMode::Named {
                name: name.unwrap_or_default(),
                style: style.unwrap_or(Style::Assign),
            }));
        }
    }
    Ok(found.flatten())
}

pub fn expand(input: &DeriveInput) -> syn::Result<TokenStream> {
    let Data::Struct(data) = &input.data else {
        return Err(Error::new_spanned(
            input,
            "`Setters` only applies to a struct",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(Error::new_spanned(
            &data.fields,
            "`Setters` needs named fields: an unnamed field has no name to derive a setter from",
        ));
    };

    let mode = struct_mode(&input.attrs)?;
    let mut methods = Vec::new();
    for field in &fields.named {
        // In `all` mode a field gets a setter unless it says `skip`; in `only` mode it needs an
        // explicit `#[setter]`. `name = ".."` overrides the method name in both modes.
        let declared = field_mode(&field.attrs)?;
        let (method_name, style) = match (mode, declared) {
            (_, Some(FieldMode::Skip)) => continue,
            (_, Some(FieldMode::Named { name, style })) => (name, style),
            (Mode::Only, None) => continue,
            (Mode::All, None) => (String::new(), Style::Assign),
        };
        let ident = field.ident.as_ref().expect("named field");
        let method = if method_name.is_empty() {
            ident.clone()
        } else {
            format_ident!("{method_name}")
        };
        let docs: Vec<&Attribute> = field
            .attrs
            .iter()
            .filter(|attr| attr.path().is_ident("doc"))
            .collect();
        let ty = &field.ty;

        // Four shapes, matching `Style`:
        // - `exact`: the field's type as written. The only form that keeps unsizing coercion
        //   (`Arc<Concrete>` -> `Arc<dyn Trait>`) working, because a generic parameter is not a
        //   coercion site.
        // - `push`: one element of the `Vec<E>`, appended.
        // - `into`: `impl Into<T>` for an `Option<T>` field, wrapped in `Some`.
        // - default: `impl Into<Option<T>>` for `Option<T>` (bare value, `Some(v)`, `None`), the
        //   field's own type otherwise.
        let (arg_ty, store) = match style {
            Style::Exact => (quote!(#ty), quote!(value)),
            Style::Push => {
                let Some(element) = inner_vec(ty) else {
                    return Err(Error::new_spanned(
                        field,
                        "`#[setter(push)]` needs a `Vec<E>` field: there is no element type to \
                         append",
                    ));
                };
                (quote!(#element), quote!(self.#ident.push(value);))
            }
            Style::Some => {
                let Some(inner) = inner_option(ty) else {
                    return Err(Error::new_spanned(
                        field,
                        "`#[setter(some)]` only applies to an `Option<T>` field",
                    ));
                };
                (quote!(#inner), quote!(::core::option::Option::Some(value)))
            }
            Style::Into => {
                let Some(inner) = inner_option(ty) else {
                    return Err(Error::new_spanned(
                        field,
                        "`#[setter(into)]` only applies to an `Option<T>` field",
                    ));
                };
                (
                    quote!(impl ::core::convert::Into<#inner>),
                    quote!(::core::option::Option::Some(::core::convert::Into::into(
                        value
                    ))),
                )
            }
            Style::Assign => match inner_option(ty) {
                Some(_) => (
                    quote!(impl ::core::convert::Into<#ty>),
                    quote!(value.into()),
                ),
                None => (quote!(#ty), quote!(value)),
            },
        };

        // `push` produces a statement of its own; the other styles are right-hand sides.
        let assign = match style {
            Style::Push => store.clone(),
            _ => quote!(self.#ident = #store;),
        };

        methods.push(quote! {
            #(#docs)*
            #[must_use]
            pub fn #method(mut self, value: #arg_ty) -> Self {
                #assign
                self
            }
        });
    }

    if methods.is_empty() {
        return Err(Error::new_spanned(
            input,
            "`Setters` generated nothing: add `#[setters(all)]` or a `#[setter]` on a field",
        ));
    }

    let name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    Ok(quote! {
        impl #impl_generics #name #ty_generics #where_clause {
            #(#methods)*
        }
    })
}
