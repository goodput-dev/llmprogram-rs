# AGENTS.md

LLMProgram for Rust: LLM programs defined in YAML, with schema-validated inputs and outputs, Tera-templated prompts, caching and logging. Published on crates.io as `llmprogram`.

## Commands

There is no CI workflow yet (#1). From the README and `Cargo.toml`:

```
cargo build
cargo test
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
```

`Cargo.lock` is gitignored, so builds resolve fresh dependency versions. Formatting and clippy have never been enforced, so check `main` first to see whether they are already clean before attributing failures to your change.

## Project layout

- `src/core/`: the library. `program.rs` (`LLMProgram`: loading, validation, templating, OpenAI calls, streaming, batch), `config.rs`, `logger.rs`.
- `src/main.rs`: the `llmprogram` CLI (clap). `src/cli.rs` is an empty placeholder (#1).
- `src/analytics.rs`, `src/dataset_generator.rs`, `src/yaml_generator.rs`: the analytics, dataset and YAML generation commands.
- `examples/`: a workspace member with sample programs, inputs and runnable examples.
- `mock-server/`: a separate crate with a mock OpenAI server on `127.0.0.1:3000`, meant for tests (#1).

## Conventions

- Errors use `anyhow` throughout the library and CLI.
- Behaviour should match the Python library, `goodput-dev/llmprogram`, which is the reference implementation.
- Tests must not call the real OpenAI API. Use `mock-server/` and `LLMProgram::new_with_options` with a `base_url`, and disable caching so Redis isn't needed.

## What not to touch

- `version` in `Cargo.toml`, `CHANGELOG.md` release entries and crates.io publishing: maintainer steps (#2 covers the metadata fix).
- README feature claims. If one looks wrong, open an issue instead of rewriting it.

## Picking work

- Start from issues labelled `agent-ready`: https://github.com/goodput-dev/llmprogram-rs/issues?q=is%3Aissue+is%3Aopen+label%3Aagent-ready
- Project board: https://github.com/orgs/goodput-dev/projects/1
- Comment on the issue to claim it before you start. One issue per pull request.
- Run build, test, fmt and clippy before opening a PR.
