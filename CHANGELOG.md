# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Cache keys include the model settings and system prompt, use a stable hash and an `llm_cache:` prefix (#14).

## [0.1.0] - 2025-08-25

### Added

- Initial release of llmprogram
- YAML-based LLM program definition
- Input/output validation with JSON schemas
- Tera templating for dynamic prompts
- OpenAI API integration
- Redis caching support
- SQLite logging of program executions
- Analytics tracking with comprehensive metrics
- Streaming responses support
- Batch processing capabilities
- CLI with commands:
  - `run` - Execute programs (single and batch mode)
  - `generate-yaml` - Generate program definitions using AI
  - `analytics` - Show analytics data
  - `generate-dataset` - Create training datasets
- Comprehensive examples and documentation

[Unreleased]: https://github.com/goodput-dev/llmprogram-rs/commits/main
[0.1.0]: https://crates.io/crates/llmprogram/0.1.0
