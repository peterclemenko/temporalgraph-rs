# REST API & `temporalgraph-server`

`temporalgraph-http` exposes an Axum REST API for `TemporalEngine`, hosted by `temporalgraph-server` and configured via `config/temporalgraph.ron`.

## Building & Starting `temporalgraph-server`

```bash
# Build with embedded Grafeo + REST + MCP transports
cargo build -p temporalgraph-server --no-default-features --features grafeo,rest,mcp-stdio,mcp-http

# Or build with all backends enabled
cargo build -p temporalgraph-server --features all-backends,rest,mcp-stdio,mcp-http

# Start the HTTP server (uses config/temporalgraph.ron by default)
cargo run -p temporalgraph-server -- serve --bind 127.0.0.1:8080

# Override config path or backend via CLI flags / env
TEMPORALGRAPH_CONFIG=config/temporalgraph.ron \
  cargo run -p temporalgraph-server --features neo4j,rest -- --backend neo4j serve
```

### Key `config/temporalgraph.ron` Knobs

- `llm`: `base_url`, `api_key`, `api_key_env`, `chat_model`, `embedding_model`, `temperature`, `timeout_ms`, `max_retries`, `initial_backoff_ms`, `max_backoff_ms`, `use_json_schema_response_format`.
- `server`: `bind_addr` (`"127.0.0.1:8080"`), `mcp_http_path` (`"/mcp"`), `request_timeout_secs` (`30`).
- `backend`: `kind` (`InMemory | Neo4j | FalkorDb | Dgraph | Grafeo`), `neo4j_uri`, `neo4j_user`, `neo4j_password_env`, `falkordb_url`, `falkordb_graph`, `dgraph_endpoint`, `grafeo_data_dir`.
- `telemetry`: `service_name`, `enable_otlp`, `otlp_endpoint`.

## Endpoints & `curl` Examples

### 1. Health & Capabilities

```bash
curl -s http://127.0.0.1:8080/healthz
# {"status":"ok"}

curl -s http://127.0.0.1:8080/capabilities
# {"driver_name":"in-memory","supports_vector_search":true,...}
```

### 2. Ingest Episode & UUID Idempotent Replay

`POST /v1/groups/{group_id}/episodes` accepts an optional `Idempotency-Key` header (UUID) or `uuid` body field (if both are supplied they must match). First ingestion returns `201 Created`; duplicate replay returns `200 OK` with `"deduplicated": true`.

Supported `source` values: `"text"` (default), `"message"`, `"json"`.

```bash
IDEM_KEY="11111111-1111-4111-8111-111111111111"

# First request -> 201 Created
curl -i -X POST http://127.0.0.1:8080/v1/groups/acme/episodes \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: ${IDEM_KEY}" \
  -d '{
    "name": "ep-1",
    "source": "message",
    "source_description": "hr-chat",
    "content": "Alice works at Acme.",
    "reference_time": "2024-01-15T00:00:00Z"
  }'

# Replay with same Idempotency-Key -> 200 OK (deduplicated: true)
curl -i -X POST http://127.0.0.1:8080/v1/groups/acme/episodes \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: ${IDEM_KEY}" \
  -d '{
    "name": "ep-1",
    "source": "message",
    "content": "Alice works at Acme.",
    "reference_time": "2024-01-15T00:00:00Z"
  }'
```

### 3. Hybrid RRF Search (`as_of`, `tx_as_of`, `include_invalid`)

`POST /v1/groups/{group_id}/search` supports `query`, `query_embedding`, `limit`, `as_of`, `tx_as_of`, `center_node_uuid`, `edge_names`, `include_invalid`, and `rrf_k`.

```bash
# Active facts search
curl -s -X POST http://127.0.0.1:8080/v1/groups/acme/search \
  -H "Content-Type: application/json" \
  -d '{"query":"Alice works","limit":10}'

# Bi-temporal replay (valid time + transaction time)
curl -s -X POST http://127.0.0.1:8080/v1/groups/acme/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Alice works",
    "as_of": "2024-03-01T00:00:00Z",
    "tx_as_of": "2024-02-01T00:00:00Z",
    "include_invalid": false
  }'
```

### 4. Entity History (`GET /v1/groups/{group_id}/entities/{uuid}/history`)

```bash
ENTITY_UUID="22222222-2222-4222-8222-222222222222"

# Full history (active + invalidated edges)
curl -s "http://127.0.0.1:8080/v1/groups/acme/entities/${ENTITY_UUID}/history"

# Point-in-time filtered history
curl -s "http://127.0.0.1:8080/v1/groups/acme/entities/${ENTITY_UUID}/history?as_of=2024-03-01T00:00:00Z"
```

### 5. Bounded Subgraph Expansion (`POST /v1/groups/{group_id}/neighbors`)

`max_hops = 0` returns only `center_node_uuid` (if present) with zero edges; `max_hops >= 1` is clamped to `1..=8`.

```bash
curl -s -X POST http://127.0.0.1:8080/v1/groups/acme/neighbors \
  -H "Content-Type: application/json" \
  -d "{
    \"center_node_uuid\": \"${ENTITY_UUID}\",
    \"max_hops\": 2,
    \"as_of\": \"2024-03-01T00:00:00Z\"
  }"
```

### 6. Idempotent Edge Invalidation (`POST /v1/groups/{group_id}/edges/{uuid}/invalidate`)

```bash
EDGE_UUID="33333333-3333-4333-8333-333333333333"

curl -s -X POST "http://127.0.0.1:8080/v1/groups/acme/edges/${EDGE_UUID}/invalidate" \
  -H "Content-Type: application/json" \
  -d '{"invalid_at":"2024-06-01T00:00:00Z"}'
# {"invalidated":true,"edge_uuid":"...","group_id":"acme","invalid_at":"2024-06-01T00:00:00Z"}
```

### 7. Dedicated Node & Episode Search (`POST /v1/groups/{group_id}/search/{nodes,episodes}`)

```bash
# Search entity nodes (with optional ontology label filter)
curl -s -X POST http://127.0.0.1:8080/v1/groups/acme/search/nodes \
  -H "Content-Type: application/json" \
  -d '{"query":"Alice","labels":["Person"],"limit":10}'

# Search episodes
curl -s -X POST http://127.0.0.1:8080/v1/groups/acme/search/episodes \
  -H "Content-Type: application/json" \
  -d '{"query":"ep-1","limit":10}'
```

### 8. Update & Delete Operations (`PUT` / `DELETE`)

```bash
# Update episode
curl -s -X PUT "http://127.0.0.1:8080/v1/groups/acme/episodes/${EPISODE_UUID}" \
  -H "Content-Type: application/json" \
  -d '{"name":"ep-1-updated"}'

# Update entity (regenerates name_embedding if name changes)
curl -s -X PUT "http://127.0.0.1:8080/v1/groups/acme/entities/${ENTITY_UUID}" \
  -H "Content-Type: application/json" \
  -d '{"name":"Alice Smith","labels":["Employee"],"attributes":{"nested":{"dept":"eng"}}}'

# Update entity edge (regenerates fact_embedding if fact changes)
curl -s -X PUT "http://127.0.0.1:8080/v1/groups/acme/edges/${EDGE_UUID}" \
  -H "Content-Type: application/json" \
  -d '{"fact":"Alice Smith works at Acme"}'

# Delete a single episode
curl -s -X DELETE "http://127.0.0.1:8080/v1/groups/acme/episodes/${EPISODE_UUID}"

# Delete all edges of a relation type in group_id
curl -s -X DELETE "http://127.0.0.1:8080/v1/groups/acme/edges?edge_name=WORKS_AT"

# Purge an entire group_id
curl -s -X DELETE "http://127.0.0.1:8080/v1/groups/acme"
```

### 9. Explicit Communities (`POST .../communities/build` & `GET .../communities`)

```bash
curl -s -X POST http://127.0.0.1:8080/v1/groups/acme/communities/build
# {"group_ids":["acme"],"communities_created":1,"sweeps":2,"converged":true}

curl -s http://127.0.0.1:8080/v1/groups/acme/communities
```

## Status Codes & RFC 9457 Error Responses

Errors are returned as `application/problem+json` (`ProblemDetails { type, title, status, detail }`):

| Condition | HTTP Status | Problem `type` |
| --- | :---: | --- |
| Blank `group_id` (e.g. `%20%20`) or invalid `Idempotency-Key` | `400 Bad Request` | `urn:temporalgraph:error:invalid-input` / `invalid-header` / `idempotency-mismatch` |
| Mismatched `query_embedding` vector dimensions (`CoreError::Driver` containing `"dimension mismatch"`) | `400 Bad Request` | `urn:temporalgraph:error:invalid-embedding` |
| Malformed JSON body or invalid UUID path parameter | `400` / `422` | Axum JSON / Path extractor rejection |
| Entity not found in `group_id` (`GET .../history`) | `404 Not Found` | `urn:temporalgraph:error:not-found` |
| Request timeout (`HttpConfig::request_timeout`) | `408 Request Timeout` | Middleware timeout |
| Upstream LLM error (`CoreError::Llm`) | `502 Bad Gateway` | `urn:temporalgraph:error:llm` |
| Graph backend unavailable (`CoreError::Driver`) | `503 Service Unavailable` | `urn:temporalgraph:error:driver` |
