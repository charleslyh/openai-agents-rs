//! Strict JSON schemas: what the API accepts, and what to do when it refuses
//!
//! `35_structured_output` shows `output_type` when everything goes smoothly. This example is its
//! companion for when it does not: where the API's rules on schemas bite, and what to do about it.
//!
//! In strict mode, OpenAI validates the model's output against your schema **on their server**
//! before it reaches you: no extra field, no wrong type, no missing required field ever gets
//! through. The trade-off is that strict mode only accepts schemas of one shape: every property
//! must be listed in `required`, and every object must set `additionalProperties: false`. A type
//! derived from Rust with `schemars` is not in that shape, so the SDK rewrites it before sending
//! it -- entirely on its own; you never call that rewrite yourself. The one place this stops being
//! invisible is an `Option<T>` field: strict mode has no concept of "optional", so it comes back
//! `required`, and a model answers `null` for "nobody" rather than omitting the field. The other
//! place is when a type cannot be rewritten without changing what it accepts, and building its
//! schema fails outright -- the rest of this example is about that case.
//!
//! Two questions this raises in practice:
//! * **If strict is safer, why is non-strict mode allowed at all?** Because some valid Rust types
//!   cannot be expressed in the restricted shape strict mode demands (a free-form map is the
//!   example here: strict schemas must name every property up front, so "any key" has no way to
//!   be written). Non-strict mode is the escape hatch for that: the schema is still sent and the
//!   SDK still validates the reply against it, but the guarantee moves from "the server cannot
//!   return a mismatch" to "the SDK catches a mismatch after the fact". Use it when a type
//!   genuinely cannot be reshaped; prefer reshaping it when you can, to keep the server-side
//!   guarantee.
//! * **What does `additionalProperties: false` actually do?** It is a JSON Schema keyword that
//!   closes an object: without it (or with it set to `true`), the model is free to add keys you
//!   never declared; with it `false`, only the listed properties are allowed. Strict mode requires
//!   `false` on every object so the model cannot hallucinate fields outside what you asked for.
//!   See <https://json-schema.org/understanding-json-schema/reference/object#additionalproperties>.
//!
//! The three functions below are **not a pipeline** -- each teaches one usable practice, not a
//! step in a sequence:
//!
//! 1. `when_a_type_refuses_to_be_strict` -- check a type against strict mode (`AgentOutputSchema::
//!    of::<T>()`, the same call `output_type` wraps) while you are still choosing types, so a type
//!    that cannot go strict is a compile-time-cheap discovery, not a surprise from your first real
//!    agent run.
//! 2. `three_ways_to_fix_a_refusal` -- once #1 refuses a type, which of the three fixes to reach
//!    for, in what order, and what each one costs you.
//! 3. `bad_replies_are_caught_too` -- call `validate_json` yourself, with hand-written strings, to
//!    unit test the error-handling path of your own code (the branch where `final_output_as::<T>()`
//!    fails). You cannot make a real model misbehave on command, so this is the only practical way
//!    to exercise that path -- not a peek at what the Runner does with it internally.
//!
//! It needs no key and makes no request.
//!
//! Observe: #1 prints an error for the free-form map, before any model call. #3 marks one reply
//!   `accepted` and the mismatching ones `rejected`. No key is needed.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example strict_schema
//! ```

#![allow(dead_code)]

mod common;

use common::print;

use std::collections::HashMap;

use opai_agents::{AgentOutputSchema, AgentOutputSchemaBase, CustomOutputSchema};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

/// A support ticket summary.
#[derive(Debug, Deserialize, JsonSchema)]
struct Ticket {
    /// One-line summary.
    title: String,
    /// Priority from 1 (low) to 5 (urgent).
    priority: u8,
    /// Who it is assigned to, if anyone.
    assignee: Option<String>,
}

/// Free-form keys: the model could invent any key, which strict mode cannot describe.
#[derive(Debug, Deserialize, JsonSchema)]
struct Labelled {
    labels: HashMap<String, String>,
}

/// The same data with named fields instead of free-form keys.
#[derive(Debug, Deserialize, JsonSchema)]
struct Labels {
    team: String,
    severity: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct LabelledFixed {
    labels: Labels,
}

/// When should you check whether a type can go strict, and how?
///
/// Call the exact function `output_type` calls -- `AgentOutputSchema::of::<T>()` -- on its own,
/// while you are still deciding the type's shape, instead of finding out from your first real
/// agent run. Some Rust types simply cannot be made strict -- here, a `HashMap` whose keys are not
/// known ahead of time, so there is no way to list them in `required` -- and the failure surfaces
/// immediately, before any model call and before the type reaches an agent at all.
fn when_a_type_refuses_to_be_strict() {
    print::tag("facet", "a type the strict form cannot express");
    show::<Labelled>("HashMap<String, String> field", true);
}

/// Given #1's refusal, which fix should you actually reach for?
///
/// Three options, in the order you should try them: reshape the data to fit strict mode (keeps
/// the server-side validation and prompt caching that strict mode gives you), turn strict mode
/// off for just that type (keeps the type as-is, falls back to the SDK validating replies after
/// the fact), or write the schema by hand when neither of those fits.
fn three_ways_to_fix_a_refusal() {
    print::tag("facet", "ways to fix it");

    // Reshape the type: named fields instead of free-form keys.
    show::<LabelledFixed>("reshape: named fields", true);

    // Opt out of strict mode for this type.
    show::<Labelled>("opt out of strict mode", false);

    // Or hand over a schema you wrote yourself, exactly as it should be sent.
    let custom = CustomOutputSchema::new(
        "verdict",
        json!({
            "type": "object",
            "properties": {"verdict": {"type": "string", "enum": ["approve", "reject"]}},
            "required": ["verdict"],
            "additionalProperties": false
        }),
        true,
    );
    print::note(&format!(
        "hand-written schema: ok (strict = {})",
        custom.is_strict_json_schema()
    ));
}

/// How do you unit test the "the model answered badly" branch of your own error handling, when
/// you cannot make a real model misbehave on command?
///
/// Call `validate_json` yourself, with strings you wrote. This is independent of #1/#2 --
/// `Ticket` here never failed to go strict -- because it is about a different failure point:
/// not "can this type become a strict schema" but "what happens when a reply does not match the
/// schema that was already built". A well-formed reply, one with the wrong field type, and plain
/// non-JSON text all fail predictably, so you can assert on that behavior in your own tests
/// instead of hoping your `.unwrap()` deep in production never meets a model having a bad day.
fn bad_replies_are_caught_too() -> Result<(), Box<dyn std::error::Error>> {
    print::tag(
        "facet",
        "validating model replies against the Ticket schema",
    );
    let ticket = AgentOutputSchema::of::<Ticket>()?;
    for reply in [
        r#"{"title":"Printer on fire","priority":5,"assignee":null}"#,
        r#"{"title":"Printer on fire","priority":"high","assignee":null}"#,
        "not json at all",
    ] {
        match ticket.validate_json(reply) {
            Ok(value) => print::tag("accepted", &value.to_string()),
            Err(error) => print::tag("rejected", &error.to_string()),
        }
    }
    Ok(())
}

/// Build `T`'s output schema the same way `output_type(..)` would, and report whether the API
/// would accept it -- used by #1 and #2 to show both a refusal and its fixes.
fn show<T>(title: &str, strict: bool)
where
    T: std::any::Any + serde::de::DeserializeOwned + JsonSchema + Send + Sync + 'static,
{
    match AgentOutputSchema::of_with::<T>(strict) {
        Ok(schema) => print::note(&format!(
            "{title}: ok (strict = {})",
            schema.is_strict_json_schema()
        )),
        Err(error) => print::note(&format!("{title}: refused\n{error}")),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    when_a_type_refuses_to_be_strict();
    three_ways_to_fix_a_refusal();
    bad_replies_are_caught_too()?;
    Ok(())
}
