# Backend Database Schemas & Bi-Temporal Storage

## Shared Logical Model

All four backends persist the same logical bi-temporal model defined in `temporalgraph-core`:

- **`EpisodicNode`**: `uuid`, `group_id`, `name`, `source` (`Text | Message | Json`), `source_description`, `content`, `valid_at`, `invalid_at`, `created_at`, `expired_at`, `entity_edges`.
- **`EntityNode`**: `uuid`, `group_id`, `name`, `labels` (supporting ontology subtypes), `summary`, `attributes` (JSON, serialized as JSON string on backends without nested map schemas), `name_embedding`, `valid_at`, `invalid_at`, `created_at`, `expired_at`.
- **`EpisodicEdge`**: links an `EpisodicNode` to a mentioned `EntityNode` (`uuid`, `group_id`, `source_node_uuid`, `target_node_uuid`, `created_at`) for provenance.
- **`EntityEdge`**: temporal fact connecting two `EntityNode`s (`uuid`, `group_id`, `source_node_uuid`, `target_node_uuid`, `name`, `fact`, `fact_embedding`, `episodes`, `attributes`, `valid_at`, `invalid_at`, `created_at`, `expired_at`).
- **`CommunityNode`**: `uuid`, `group_id`, `name`, `summary`, `member_entity_uuids`, `created_at` (built explicitly via `build_communities` and persisted via `GraphDriver::save_communities_batch`).

### Contradiction & Invalidation Semantics

Contradicting or explicitly invalidated facts are **never hard-deleted**:
- `invalidate_edge(group_id, edge_uuid, invalid_at, expired_at)` sets `invalid_at` (domain validity end) and `expired_at` (transaction-time end) on the existing edge.
- Active queries (`as_of = None, include_invalid = false`) filter to `invalid_at.is_none() && expired_at.is_none()`.
- Point-in-time queries filter half-open intervals: `valid_at <= as_of < invalid_at` and `created_at <= tx_as_of < expired_at`.

---

## Neo4j (`temporalgraph-driver-neo4j`)

- **Labels & Relationships**:
  - Nodes: `:Episodic`, `:Entity`, `:Community`
  - Relationships: `(:Episodic)-[:MENTIONS]->(:Entity)`, `(:Entity)-[:RELATES_TO]->(:Entity)`
- **Exact `ensure_indexes()` DDL**:
  ```cypher
  CREATE CONSTRAINT episodic_group_uuid_unique IF NOT EXISTS FOR (e:Episodic) REQUIRE (e.group_id, e.uuid) IS UNIQUE;
  CREATE CONSTRAINT entity_group_uuid_unique IF NOT EXISTS FOR (n:Entity) REQUIRE (n.group_id, n.uuid) IS UNIQUE;
  CREATE INDEX entity_group_name IF NOT EXISTS FOR (n:Entity) ON (n.group_id, n.name);
  CREATE FULLTEXT INDEX entity_edge_fact_fulltext IF NOT EXISTS FOR ()-[r:RELATES_TO]-() ON EACH [r.fact];
  CREATE VECTOR INDEX entity_edge_fact_vector IF NOT EXISTS
    FOR ()-[r:RELATES_TO]-() ON (r.fact_embedding)
    OPTIONS { indexConfig: { `vector.dimensions`: <vector_dimensions>, `vector.similarity_function`: 'cosine' } };
  ```
- **Scoping & Queries**:
  - Every `MATCH`/`MERGE` scopes by `group_id: $group_id`.
  - `list_episodes`: `MATCH (e:Episodic { group_id: $group_id }) RETURN e ORDER BY e.valid_at DESC, e.uuid ASC LIMIT $limit`.
  - `get_subgraph`: `max_hops == 0` returns only `center_uuid`; `>= 1` clamps to `1..=8` and runs `MATCH (center)-[r:RELATES_TO*1..{hops}]-(other)` filtered by `matches_temporal(as_of, None, false)`.
  - `apply_edge_delta`: runs invalidations and upserts in a single Bolt transaction (`Graph::start_txn()`), validating `fact_embedding.len() == vector_dimensions` before commit.
  - `cleanup_group` / `delete_group`: `MATCH (n { group_id: $group_id }) DETACH DELETE n`.
  - `delete_episode`: `MATCH (e:Episodic { group_id: $group_id, uuid: $uuid }) ... DETACH DELETE e`.
  - `delete_entity_edges_by_type`: `MATCH ()-[r:RELATES_TO { group_id: $group_id, name: $edge_name }]->() ... DELETE r`.

---

## FalkorDB (`temporalgraph-driver-falkordb`)

- **Tenant Graph Keys**: Each `group_id` is isolated into its own FalkorDB graph key via `graph_key_for_group(group_id)` = `"{graph_name}:{group_id}"` (plus `group_id` property predicates on all nodes/edges).
- **Nodes & Relationships**: `:Episodic`, `:Entity`, `:Community`, and `[:RELATES_TO]` store a serialized JSON `payload` alongside indexed scalar properties (`group_id`, `uuid`, `name`, `fact`, `fact_embedding: vecf32(...)`).
- **Exact `ensure_indexes()` Statements**:
  ```cypher
  CREATE INDEX FOR (e:Episodic) ON (e.group_id, e.uuid);
  CREATE INDEX FOR (n:Entity) ON (n.group_id, n.uuid);
  CREATE INDEX FOR (n:Entity) ON (n.group_id, n.name);
  CREATE FULLTEXT INDEX FOR (n:Entity) ON (n.name, n.summary);
  CREATE VECTOR INDEX FOR ()-[r:RELATES_TO]-() ON (r.fact_embedding)
    OPTIONS { dimension: <vector_dimensions>, similarityFunction: 'cosine' };
  ```
- **Traversal & Limitations**:
  - `get_subgraph`: `max_hops == 0` returns only `center_uuid`; `>= 1` clamps to `1..=8` and runs `MATCH p = (c:Entity { group_id: $group_id, uuid: $center_uuid })-[:RELATES_TO*1..{hops}]-(o:Entity { group_id: $group_id }) UNWIND relationships(p) AS rel RETURN DISTINCT rel.payload`.
  - `supports_transactions: false`: separate `GRAPH.QUERY` calls for invalidation and upsert are not cross-command atomic.
  - `delete_group_graph(group_id)`: executes `GRAPH.DELETE {graph_name}:{group_id}` and evicts the key from `indexed_graphs`.

---

## Dgraph (`temporalgraph-driver-dgraph`)

- **Exact `ensure_schema()` DQL Schema (`DGRAPH_SCHEMA`)**:
  ```graphql
  tg_kind: string @index(exact) .
  tg_group_id: string @index(exact) .
  tg_uuid: string @index(exact) .
  tg_name: string @index(exact, term) .
  tg_name_lower: string @index(exact) .
  tg_source: string .
  tg_source_description: string .
  tg_content: string .
  tg_labels: [string] .
  tg_summary: string .
  tg_attributes: string .
  tg_edge_name: string @index(exact) .
  tg_fact: string @index(fulltext) .
  tg_episodes: [string] .
  tg_entity_edges: [string] .
  tg_source_uuid: string @index(exact) .
  tg_target_uuid: string @index(exact) .
  tg_valid_at: datetime @index(hour) .
  tg_invalid_at: datetime .
  tg_created_at: datetime .
  tg_expired_at: datetime .
  tg_embedding_json: string .
  ```
- **Representation & Search**:
  - Episodes (`tg_kind: "episode"`), entities (`tg_kind: "entity"`), episodic edges (`tg_kind: "episodic_edge"`), entity edges (`tg_kind: "entity_edge"`), and communities (`tg_kind: "community"`) are stored as Dgraph UIDs queried via `/api.Dgraph/Query` with `commit_now: true` upserts (retried on transient `Aborted`).
  - `supports_vector_search` is `false` (`max_embedding_dims: None`); `TemporalEngine::search` performs Rust-side RRF over `tg_fact` fulltext (`anyoftext`) and `get_subgraph` BFS traversal (`max_hops` clamped to `1..=8`, `0` = center only).
  - `list_episodes` sorts in Rust by `valid_at DESC, uuid ASC` to ensure deterministic ordering regardless of Dgraph's `hour` datetime index granularity.
  - `cleanup_group`: deletes all 22 `tg_*` predicates via `del_nquads` (`uid(u) <pred> * .`) for `eq(tg_group_id, $group_id)`.

---

## Grafeo (`temporalgraph-driver-grafeo`)

- **Storage Layout**: Delegates to `InMemoryGraphDriver` (`DashMap<String, GroupStore>`) with optional `data_dir: Option<PathBuf>` persistence.
- **Persistence & Reopen**: When `data_dir` is `Some(dir)` and `read_only` is `false`, `GrafeoDriver::open` loads `dir/snapshot.json` if present, and every mutating write atomically writes `snapshot.json.tmp` and renames to `snapshot.json` under a `Mutex`.
- **Capabilities**: `supports_vector_search`, `supports_fulltext_search`, and `supports_graph_traversal` are configurable via `GrafeoConfig` (all default to `true`); `supports_transactions` and `supports_batch_writes` are `false`; `max_embedding_dims` is `None`.

---

## Side-by-Side Comparison

| Dimension | Neo4j | FalkorDB | Dgraph | Grafeo |
| --- | --- | --- | --- | --- |
| **Multi-tenancy** | `group_id` property on all nodes/rels | Dedicated graph key `{graph_name}:{group_id}` + `group_id` filter | `tg_group_id` exact index on all UIDs | `DashMap` keyed by `group_id` |
| **Indexes** | Unique constraints + range + fulltext + vector | Property + fulltext + vector (`vecf32`) | DQL `exact`, `term`, `fulltext`, `hour` | In-memory scan / cosine similarity |
| **Vector search path** | `db.index.vector.queryRelationships` | `db.idx.vector.queryRelationships` | `None` (Rust-side RRF fallback) | In-memory cosine similarity |
| **Invalidation atomicity** | Atomic (`apply_edge_delta` Bolt txn) | Non-atomic across `GRAPH.QUERY` calls | Single DQL upsert mutation (`commit_now`) | Non-transactional (`Mutex`-serialized snapshot) |
| **`max_hops` clamping** | `0` = center only; `>=1` clamped `1..=8` | `0` = center only; `>=1` clamped `1..=8` | `0` = center only; `>=1` clamped `1..=8` | `0` = center only; `>=1` clamped `1..=8` |
| **Cleanup mechanism** | `MATCH (n { group_id: $group_id }) DETACH DELETE n` | `GRAPH.DELETE {graph_name}:{group_id}` | `del_nquads` across all `tg_*` predicates | Drop `TempDirGuard` / remove `data_dir` |
