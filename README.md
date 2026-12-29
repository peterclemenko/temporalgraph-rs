# temporalgraph-rs

Bi-temporal knowledge graph engine in Rust with pluggable graph backends, declarative RON ontologies with parent-type hierarchies, OpenAI-compatible LLM extraction/embeddings (with semaphore pacing and relative temporal resolution), explicit bounded label-propagation communities, REST (`/v1`) and MCP (`stdio` / HTTP) servers, and event-driven broker ingestion.

## Requirements

- **Rust toolchain**: `rustc >= 1.99.0` (required by `grafeo-core` / `grafeo-common` `0.6.2` when building `grafeo` or `--features all-backends`).
- **Nix (optional)**: `nix develop` provides the pinned Rust toolchain, `just`, `cmake`, `pkg-config`, `openssl`, `protobuf`, `zlib`, `podman`, and pre-commit hooks.
- **Containers**: Rootless `podman` (or `docker`) with `docker.io` unqualified search registry configured (see `config/containers-registries.conf` and `nix/modules/devshell.nix`).

## Documentation

- [Rust Library Guide](docs/library.md) — embedding `temporalgraph-core`, `temporalgraph-llm`, and backend drivers (`grafeo`, `neo4j`, `falkordb`, `dgraph`)
- [REST API & Server Guide](docs/rest.md) — running `temporalgraph-server` with `config/temporalgraph.ron`, `/v1` endpoints, `curl` examples, and RFC 9457 errors
- [MCP Server (`stdio`) Guide](docs/mcp.md) — configuring `rmcp` `stdio` in agent harnesses, tool schemas, `group_id` scoping, and `stderr`-only logging
- [Eventing Guide](docs/eventing.md) — `temporalgraph-events` broker adapters (`nats`, `mqtt`, `kafka`), post-commit emission, W3C `traceparent`, and backpressure
- [Backend Database Schemas](docs/schemas.md) — logical bi-temporal model and concrete Neo4j, FalkorDB, Dgraph, and Grafeo schemas, indexes, and comparisons

## Backend `DriverCapabilities` Matrix (`v0.1.0`)

| Backend | `supports_vector_search` | `supports_fulltext_search` | `supports_graph_traversal` | `supports_transactions` | `supports_batch_writes` | `max_embedding_dims` | Notes |
| --- | :---: | :---: | :---: | :---: | :---: | --- | --- |
| `neo4j` | `true` | `true` | `true` | `true` | `true` | `Some(vector_dimensions)` (default `1536`) | Native Cypher vector + fulltext indexes; atomic `apply_edge_delta` Bolt transaction. |
| `falkordb` | `true` | `true` | `true` | `false` | `false` | `Some(vector_dimensions)` (default `1536`) | Native `RELATES_TO.fact_embedding` vector index (`vecf32` / `db.idx.vector.queryRelationships`) + `group_id` graph-key isolation. Separate `GRAPH.QUERY` calls are not cross-command atomic. |
| `dgraph` | `false` | `true` | `true` | `true` | `true` | `None` | Uses DQL fulltext/term filtering + Rust-side RRF fusion (no native vector predicate in `v0.1.0`). |
| `grafeo` | `true`* | `true`* | `true`* | `false` | `false` | `None` | *Configurable via `GrafeoConfig`. Backed by `InMemoryGraphDriver` in `v0.1.0` (`grafeo-core` `0.6.2` low-level primitives are gated behind `experimental-grafeo-core`). |

- **`get_subgraph` `max_hops` semantics**: Across all four backends and `InMemoryGraphDriver`, `max_hops == 0` returns only the `center_uuid` node (if present) with zero edges, and `max_hops >= 1` is clamped to `1..=8`.
- **`list_episodes` ordering**: All backends order episodes by `valid_at DESC` with deterministic `uuid ASC` tie-breaking.

## Quick Start

### Build & Unit Tests

```bash
# Enter Nix devshell (provides rustc >= 1.99.0, cmake, pkg-config, openssl, just, podman)
nix develop

# Workspace clippy across all backends
cargo clippy --workspace --all-targets --features all-backends -- -D warnings

# Core, LLM, and HTTP unit/integration tests
cargo test -p temporalgraph-core -p temporalgraph-llm -p temporalgraph-http

# Event broker bridge tests (requires cmake + pkg-config for rdkafka-sys)
cargo test -p temporalgraph-events --features all-brokers
```

### Backend Integration Matrix

Each containerized recipe binds ephemeral loopback host ports (`-p 127.0.0.1::...`), discovers the assigned port via `podman port`, polls readiness, runs the shared `temporalgraph-core` contract suite, and removes the container and temp directory on `EXIT`:

```bash
# Run all four backends sequentially (grafeo, neo4j, falkordb, dgraph)
just test-integration-all

# Or run a single backend
just test-integration-grafeo
just test-integration-neo4j
just test-integration-falkordb
just test-integration-dgraph
```

Override `NEO4J_URI`, `FALKORDB_URL`, or `DGRAPH_ADDR` to run against an already-running instance instead of launching an ephemeral container.

### Running the Server

```bash
# REST + MCP stdio using config/temporalgraph.ron (defaults to InMemory backend)
cargo run -p temporalgraph-server -- --config config/temporalgraph.ron serve
```

> [!NOTE]
> In `mcp-stdio` mode, all `tracing` logs are routed strictly to `stderr` so `stdout` remains clean for JSON-RPC frames.

### Nix Checks & Packaging

```bash
nix flake check
nix build .#default
```
