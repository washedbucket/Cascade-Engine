//! `inference <model.gguf> <prompt>`: the engine on its own, without the rest of Cascade.

use anyhow::Result;
use clap::Parser;
use inference_engine::engine::{self, local::GenerateOptions};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about = "Runs a model with the Cascade inference engine")]
struct Cli {
    /// A GGUF or Hugging Face model.
    #[doc = " A GGUF or Hugging Face model."]
    model: PathBuf,
    prompt: String,
    #[arg(long, default_value_t = 128)]
    tokens: usize,
    #[arg(long, default_value_t = 4096)]
    context: usize,
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    #[arg(long)]
    system: Option<String>,
    /// Send the prompt as it is, without the model's chat template.
    #[doc = " Send the prompt as it is, without the model's chat template."]
    #[arg(long)]
    raw: bool,
    /// Print timings as JSON on standard error.
    #[doc = " Print timings as JSON on standard error."]
    #[arg(long)]
    stats: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut options = GenerateOptions {
        max_tokens: cli.tokens,
        context: cli.context,
        system: cli.system,
        apply_template: !cli.raw,
        ..Default::default()
    };
    options.sampling.temperature = cli.temperature;
    let report = engine::run_local(&cli.model, &cli.prompt, &options)?;
    if cli.stats {
        eprintln!("{}", serde_json::to_string(&report)?);
    }
    Ok(())
}
