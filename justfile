# crisp justfile (Pure-Rust local speech enhancement powered by Candle)

set positional-arguments

# === Default ===

# List available commands
default:
    @just --list

# === Install ===

# Install the pure-Rust crisp CLI (Metal + Accelerate auto-enabled on macOS)
install:
    cargo install --path . --locked

# Install with NVIDIA CUDA + cuDNN support (Linux)
install-cuda:
    cargo install --path . --locked --features cudnn

# Download official weights into the Hugging Face Hub cache (never copies into ~/tools)
download-weights:
    hf download ResembleAI/resemble-enhance --include "enhancer_stage2/*"

# Install the CLI and provision official weights into the HF cache
install-all: install
    just download-weights

# === Building ===

# Debug build
build:
    cargo build

# Release build (Metal + Accelerate on macOS, CPU on Linux)
build-release:
    cargo build --release

# Release build with CUDA + cuDNN (Linux/NVIDIA)
build-cuda:
    cargo build --release --features cudnn

# Fast compile check
check:
    cargo check

# === Testing ===

# Run unit + CLI contract tests
test:
    cargo test

# Bounded semantic CLI contract checks (no model weights or GPU required)
agent-check: test

# Run tests verbosely
test-v:
    cargo test -- --nocapture

# === Code Quality ===

# Format code
fmt:
    cargo fmt --all

# Check formatting
fmt-check:
    cargo fmt --all -- --check

# Run clippy
clippy:
    cargo clippy -- -D warnings

# Alias for clippy
lint: clippy

# Auto-fix clippy warnings
fix:
    cargo clippy --fix --allow-dirty

# Run all checks
check-all: fmt-check clippy test

# === Development ===

# Build and run with arguments
run *args:
    cargo run --release -- {{args}}

# Quick A/B sample: `just sample demo.wav 10`
sample INPUT PREVIEW='10':
    cargo run --release -- {{INPUT}} --preview {{PREVIEW}}

# === Clean ===

# Clean build artifacts
clean:
    cargo clean

# === Release ===

# Release build and show binary size
release-size: build-release
    @echo "Binary size:"
    @ls -lh target/release/crisp

# Release: bump version, commit, tag, push private, export+push public mirror
release version:
    #!/usr/bin/env bash
    set -euo pipefail
    VERSION="{{version}}"
    if [[ ! "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "Error: Version must be in format X.Y.Z"
        exit 1
    fi
    echo "Bumping version to $VERSION"
    sed -i.bak -E "s/^version = \"[0-9]+\.[0-9]+\.[0-9]+\"/version = \"$VERSION\"/" Cargo.toml
    rm -f Cargo.toml.bak
    cargo check --quiet
    git add Cargo.toml Cargo.lock
    git commit -m "chore: bump version to $VERSION"
    git tag -a "v$VERSION" -m "Release v$VERSION"
    git push origin main "v$VERSION"
    # The public repository receives the snapshot and the tag; the tag push
    # starts the release workflow there.
    byt publish export --tag "v$VERSION" --push -m "crisp $VERSION"
    echo "Release v$VERSION published; the release workflow starts on the tag."

# Check release readiness
release-check:
    just check-all
