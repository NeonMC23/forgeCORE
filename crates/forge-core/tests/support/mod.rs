//! Shared fixture resolution for integration tests.
//!
//! Deterministic tiny fixtures are committed under `tests/fixtures/gguf/`.
//! An explicit `FORGE_*` environment variable overrides the committed fixture
//! (useful for testing against a real model), but a missing/invalid override
//! is a hard error instead of a silent skip.

#![allow(dead_code)] // Shared module compiled into multiple integration test crates.

use std::path::{Path, PathBuf};

pub const TINY_LLAMA: &str = "tiny-llama.gguf";
pub const TINY_TOK: &str = "tiny-tok.gguf";
pub const TINY_BPE: &str = "tiny-bpe.gguf";
pub const TINY_DSV4: &str = "tiny-dsv4.gguf";
pub const TINY_QWEN2MOE: &str = "tiny-qwen2moe.gguf";
pub const TINY_GPTNEOX: &str = "tiny-gptneox.gguf";

fn repo_fixture(default_file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("gguf")
        .join(default_file)
}

/// Resolve a fixture from `env_var`, falling back to the committed default.
/// Panics with an actionable message when neither is available.
pub fn fixture_path(env_var: &str, default_file: &str) -> PathBuf {
    let path = match std::env::var_os(env_var) {
        Some(value) => PathBuf::from(value),
        None => repo_fixture(default_file),
    };
    assert!(
        path.is_file(),
        "{env_var} fixture not found at {}; set {env_var} or regenerate committed \
         fixtures with scripts/generate-gguf-fixtures.sh (see docs/VERIFICATION.md)",
        path.display()
    );
    path
}

/// Resolve an opt-in external-model fixture. These tests are marked
/// `#[ignore = ...]`; running them explicitly without the prerequisite must
/// fail with a clear message rather than silently reporting success.
pub fn external_fixture_path(env_var: &str, requirement: &str) -> PathBuf {
    let value = std::env::var_os(env_var).unwrap_or_else(|| {
        panic!("{requirement}: set {env_var} to a compatible local GGUF fixture")
    });
    let path = PathBuf::from(value);
    assert!(
        path.is_file(),
        "{requirement}: {env_var} points to a missing file: {}",
        path.display()
    );
    path
}
