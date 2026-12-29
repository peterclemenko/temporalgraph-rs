# Embedding `temporalgraph-rs` as a Rust Library

Embed `temporalgraph-core`, `temporalgraph-llm`, and one or more backend drivers (`grafeo`, `neo4j`, `falkordb`, `dgraph`) directly in your Rust application without running an HTTP or MCP server.

## Requirements & `Cargo.toml` Setup

- **Rust toolchain**: `rustc >= 1.99.0` when using `temporalgraph-driver-grafeo` (required by `grafeo-core` / `grafeo-common` `0.6.2`).

Add the core engine, LLM client, and the driver crate(s) you need:

```toml
[dependencies]
temporalgraph-core = "0.1.0"
temporalgraph-llm = "0.1.0"

# Pick one or more backends:
temporalgraph-driver-grafeo = "0.1.0"
# temporalgraph-driver-neo4j = "0.1.0"
# temporalgraph-driver-falkordb = "0.1.0"
# temporalgraph-driver-dgraph = "0.1.0"

chrono = "0.4"
tokio = { version = "1", features = ["full"] }
uuid = { version = "1", features = ["v4"] }
```

### Workspace Feature Flags

- `temporalgraph-core`:
  - `test-support`: exposes `temporalgraph_core::test_support` (`ContractMockLlm`, `run_driver_contract_suite`, `run_graphiti_feature_suite`, `run_episodic_temporal_suite`, `run_differential_parity_suite`, `run_concurrency_contract_suite`, `run_edge_case_contract_suite`, `run_capability_honesty_suite`, `run_persistence_reopen_suite`).
- `temporalgraph-driver-grafeo`:
  - `integration`: enables `tests/integration.rs`.
  - `experimental-grafeo-core`: exposes low-level `grafeo_core::{ChunkedAdjacency, Edge, Node, RowGroupStore}` primitives under `experimental_grafeo_core`.
- `temporalgraph-driver-neo4j`, `temporalgraph-driver-falkordb`, `temporalgraph-driver-dgraph`:
  - `integration`: enables `tests/integration.rs` (marked `#[ignore]` by default; requires a running database).

## Opening a Driver & Initializing Schema/Indexes

```rust
use std::sync::Arc;
use temporalgraph_core::{GraphDriver, TemporalEngine};
use temporalgraph_llm::{LlmEndpointConfig, OpenAiCompatibleClient};

// Option A: Embedded Grafeo (persists snapshot.json when data_dir is Some)
use temporalgraph_driver_grafeo::{GrafeoConfig, GrafeoDriver};
let driver = Arc::new(GrafeoDriver::open(GrafeoConfig {
    data_dir: Some("./data/grafeo".into()),
    ..Default::default()
})?);

// Option B: Neo4j
// use temporalgraph_driver_neo4j::{Neo4jConfig, Neo4jDriver};
// let driver = Arc::new(Neo4jDriver::connect(Neo4jConfig {
//     uri: "bolt://127.0.0.1:7687".to_string(),
//     user: "neo4j".to_string(),
//     password: std::env::var("NEO4J_PASSWORD")?,
//     vector_dimensions: 768,
//     ..Default::default()
// }).await?);
// driver.ensure_indexes().await?;

// Option C: FalkorDB
// use temporalgraph_driver_falkordb::{FalkorDbConfig, FalkorDbDriver};
// let driver = Arc::new(FalkorDbDriver::connect(FalkorDbConfig {
//     url: "redis://127.0.0.1:6379".to_string(),
//     graph_name: "temporalgraph".to_string(),
//     vector_dimensions: 768,
// }).await?);
// driver.ensure_indexes().await?;

// Option D: Dgraph
// use temporalgraph_driver_dgraph::{DgraphConfig, DgraphDriver};
// let driver = Arc::new(DgraphDriver::connect(DgraphConfig {
//     endpoint: "http://127.0.0.1:9080".to_string(),
// }).await?);
// driver.ensure_schema().await?;

let llm = Arc::new(OpenAiCompatibleClient::new(LlmEndpointConfig {
    base_url: "http://localhost:11434/v1".to_string(),
    chat_model: "qwen2.5:14b".to_string(),
    embedding_model: Some("nomic-embed-text".to_string()),
    ..Default::default()
})?);

let engine = TemporalEngine::new(driver.clone(), llm);
```

## Core Bi-Temporal Workflows

```rust
use chrono::{TimeZone, Utc};
use temporalgraph_core::{EpisodeInput, EpisodeSource, SearchQuery};
use uuid::Uuid;

let group_id = "org-acme";
let ep_uuid = Uuid::new_v4();

// 1. Ingest with explicit UUID for idempotent replay
let ep1 = EpisodeInput {
    uuid: Some(ep_uuid),
    tenant_id: Some("tenant-1".to_string()),
    group_id: group_id.to_string(),
    name: "hire-alice".to_string(),
    source: EpisodeSource::Message, // or EpisodeSource::Text / EpisodeSource::Json
    source_description: "hr-chat".to_string(),
    content: "Alice joined Acme as Staff Engineer.".to_string(),
    reference_time: Utc.with_ymd_and_hms(2024, 1, 15, 0, 0, 0).unwrap(),
};

let first = engine.ingest_episode(ep1.clone()).await?;
assert!(!first.deduplicated);

let replay = engine.ingest_episode(ep1).await?;
assert!(replay.deduplicated); // No duplicate edges created

let tx_cutoff = Utc::now();

// 2. Contradiction / superseding fact (sets invalid_at & expired_at on old edge without deleting)
let ep2 = engine
    .ingest_episode(EpisodeInput {
        uuid: None,
        tenant_id: Some("tenant-1".to_string()),
        group_id: group_id.to_string(),
        name: "alice-moves".to_string(),
        source: EpisodeSource::Json,
        source_description: "hr-webhook".to_string(),
        content: "Alice now works at Globex.".to_string(),
        reference_time: Utc.with_ymd_and_hms(2024, 6, 1, 0, 0, 0).unwrap(),
    })
    .await?;

// 3. Hybrid RRF search (current active facts)
let current = engine.search(SearchQuery::new(group_id, "Alice works")).await?;

// 4. Point-in-time (as_of) & transaction-time (tx_as_of) replay
let mut past = SearchQuery::new(group_id, "Alice works");
past.as_of = Some(Utc.with_ymd_and_hms(2024, 3, 1, 0, 0, 0).unwrap());
past.tx_as_of = Some(tx_cutoff);
let march_facts = engine.search(past).await?;

// 5. Include invalidated history in search
let mut with_history = SearchQuery::new(group_id, "Alice works");
with_history.include_invalid = true;
let all_facts = engine.search(with_history).await?;

// 6. Entity history & bounded subgraph expansion (max_hops 0 = center only, >=1 clamped to 1..=8)
if let Some(alice) = driver.find_entity_by_name(group_id, "Alice").await? {
    let history = driver.get_entity_edges(group_id, alice.uuid).await?;
    let subgraph = engine.get_subgraph(group_id, alice.uuid, 2, None).await?;
    println!("history={} nodes={} edges={}", history.len(), subgraph.nodes.len(), subgraph.edges.len());
}

// 7. Explicit, idempotent edge invalidation
if let Some(hit) = current.first() {
    engine
        .invalidate_edge(
            Some("tenant-1"),
            group_id,
            hit.edge.uuid,
            Utc.with_ymd_and_hms(2024, 9, 1, 0, 0, 0).unwrap(),
        )
        .await?;
}
```

## `DriverCapabilities` Matrix

Every driver reports its runtime capabilities via `driver.capabilities()`:

| Backend | `supports_vector_search` | `supports_fulltext_search` | `supports_graph_traversal` | `supports_transactions` | `supports_batch_writes` | `max_embedding_dims` | Behavioral Notes |
| --- | :---: | :---: | :---: | :---: | :---: | --- | --- |
| `grafeo` | `true`* | `true`* | `true`* | `false` | `false` | `None` | *Configurable via `GrafeoConfig`. Persists `snapshot.json` when `data_dir` is `Some`. |
| `neo4j` | `true` | `true` | `true` | `true` | `true` | `Some(vector_dimensions)` | Native Cypher vector + fulltext indexes; atomic Bolt transactions (`apply_edge_delta`). Rejects mismatched query vector dims with `CoreError::Driver`. |
| `falkordb` | `true` | `true` | `true` | `false` | `false` | `Some(vector_dimensions)` | Isolated `{graph_name}:{group_id}` graph keys; separate `GRAPH.QUERY` calls are not cross-command atomic. Rejects mismatched query vector dims with `CoreError::Driver`. |
| `dgraph` | `false` | `true` | `true` | `true` | `true` | `None` | DQL fulltext/term search + Rust-side RRF fusion (`rank_vector == None` in `ScoredFact`). |

- **`get_subgraph` `max_hops` clamping**: Across all four drivers and `InMemoryGraphDriver`, `max_hops == 0` returns only `center_uuid` (if present in `group_id`) with zero edges, and `max_hops >= 1` is clamped to `1..=8`.
- **`list_episodes` ordering**: All backends order by `valid_at DESC` with deterministic `uuid ASC` tie-breaking.
