//! Multimodal input: text, images, audio and files in one message
//!
//! `Runner::run`'s input is a plain string (`InputLike::Text`) or a list of Responses-format items
//! (`InputLike::Items`) — `Vec<serde_json::Value>`. That list already supports more than text: one
//! input item's `content` can be several *parts* (`input_text`, `input_image`, `input_audio`,
//! `input_file`), and the Responses API forwards them almost unchanged (the Chat Completions
//! adapter translates each one). What was missing was a typed way to build that list.
//!
//! * [`ContentPart`] is a chainable builder over the same wire shape, one constructor per kind:
//!   `ContentPart::text(..)`, `ContentPart::image_url(..).detail(..)`, `ContentPart::audio(..)`,
//!   `ContentPart::file_data(..).filename(..)` / `ContentPart::file_id(..)`.
//! * `ItemHelpers::user_message(parts)` wraps a list of parts into one `{"role": "user", ...}`
//!   input item, ready for `Runner::run(&agent, vec![message], ..)`.
//!
//! This is the input side only: a tool cannot hand an image or a file back to the model (see
//! `docs/DEVIATIONS.md` D-044); that is a separate, larger gap.
//!
//! Observe: The model names what is in the photo (httpbin's fixed sample JPEG). The narrated
//!   `[user]` line only shows the question's text (the narrator finds text parts to print; it
//!   does not render images), but the image was sent — the answer is evidence of that.
//!
//! Requires: `OPENAI_API_KEY`, `OPENAI_MODEL`. Optional: `OPENAI_BASE_URL`. The model must accept
//!   image input (most current chat models do); a text-only model answers about not being able to
//!   see the image.
//!
//! ```bash
//! cargo run -p opai-agents-examples --example multimodal_input
//! ```

mod common;

use common::narrator::Narrator;

use opai_agents::{Agent, ContentPart, ItemHelpers, RunOptions, Runner};

/// A small, reliably reachable test image (httpbin's fixed sample JPEG).
const TEST_PHOTO: &str = "https://httpbin.org/image/jpeg";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::new("Assistant")
        .instructions("Describe what you are shown, in one short sentence.")
        .model(common::model()?)
        .model_settings(common::model_settings());

    let message = ItemHelpers::user_message([
        ContentPart::text("What is in this picture?"),
        ContentPart::image_url(TEST_PHOTO).detail("auto"),
    ]);

    Runner::run(
        &agent,
        vec![message],
        RunOptions::new().hooks(Narrator::new()),
    )
    .await?;
    Ok(())
}
