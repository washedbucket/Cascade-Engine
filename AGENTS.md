# Agents guide

LLM inference engine in pure Rust: GGUF and Hugging Face models on CPU, CUDA and Vulkan.

This file is for AI agents working in this repository. People should read `CONTRIBUTING.md` first.

## Start here

1. Read `README.md`, then the comment at the top of every file you plan to change. Each source file starts with a comment that says what it does.
2. The repositories are checked out side by side (see `CONTRIBUTING.md`). Paths to sibling folders such as `../Libs` assume that layout.
3. Find the existing code for what you need before writing new code. Reuse the helpers of this repository and of `Libs`.

## Layout

- `cli/`: the command line program
- `crates/`: workspace crates, one folder each
- `docs/`: long-form documentation, one file per topic
- `engine/`: the inference engine itself
- `plugins/`: editor and tool integrations
- `reach/`: reaching models and hardware over the network
- `train/`: training and fine-tuning

## How to work

- Make the smallest change that fully solves the task, and finish every part it touches: callers, tests, docs.
- Do not add an outside dependency. Write what is needed, or use what `Libs` already has.
- Write comments that explain why, next to the code: `//!` at the top of a Rust file, `///` on an item. Keep the comments that are already there.
- Add or update tests with the change. Fix the cause of a bug once, in the shared code, not in each caller.
- Never print, store or commit tokens, keys or passwords. Do not read credential files.
- Do not push, publish, delete or rewrite history unless the person you work for asked for it.
- If a request is unclear, ask before guessing. If you cannot verify something, say so.

## Checking your work

```sh
rustfmt --edition 2024 --check $(git ls-files '*.rs')
cargo clippy --workspace
cargo test -p <crate you changed>
```

Run `cargo check --workspace` before you say a change is done. Tests that need a model, a GPU or the network skip themselves when it is missing; say so when you could not run them.

## When you finish

Say what changed, what you ran and what you did not run. One topic per commit, with a short first line that says what changed.

You are free to use AI agents here, but the person who sends the change must read the code and know what it does.
