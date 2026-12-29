default:
    @just --list

# Run pre-commit hooks on all files, including autoformatting
pre-commit-all:
    pre-commit run --all-files

# Run 'cargo run' on the server
run *ARGS:
    cargo run -p temporalgraph-server -- {{ARGS}}

# Check all workspace crates and targets
check:
    cargo check --workspace --all-targets

# Run temporalgraph-core unit and integration tests
test-core:
    cargo test -p temporalgraph-core

# Build temporalgraph-server for a specific backend (grafeo, neo4j, falkordb, dgraph)
build-server backend="grafeo":
    cargo build -p temporalgraph-server --no-default-features --features {{backend}},rest,mcp-stdio,mcp-http

# Build temporalgraph-server with all backends and transports
build-all:
    cargo build -p temporalgraph-server --features all-backends,rest,mcp-stdio,mcp-http

# Run Nix flake checks
nix-check:
    nix flake check

# Alias for nix-check
nix-flake-check:
    nix flake check

# Run 'bacon' to run the project (auto-recompiles)
watch *ARGS:
    bacon --job run -- -- {{ ARGS }}
