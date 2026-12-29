# MCP Server (`stdio` and Streamable HTTP)

`temporalgraph-mcp` exposes `TemporalEngine` tools and read-only resources using `rmcp`.

> [!IMPORTANT]
> In `mcp-stdio` mode, `tracing` and all diagnostic logs are directed **strictly to `stderr`** (`temporalgraph_core::telemetry::init_stdio_telemetry`, with `with_writer(std::io::stderr)` and `with_ansi(false)`) so `stdout` remains clean JSON-RPC framing.
>
> When OTLP export is enabled via `config/temporalgraph.ron` (`telemetry.enable_otlp: true`) or `OTEL_EXPORTER_OTLP_ENDPOINT` / `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` / `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (plus optional `OTEL_SERVICE_NAME` and `RUST_LOG`), `tracing` spans and events are bridged to OpenTelemetry (`tracing-opentelemetry` + `OpenTelemetryTracingBridge`) with `trace_id`/`span_id` correlation, and `TelemetryGuard` calls `force_flush()` + ordered `shutdown()` on exit so tail logs are not lost.

## Agent Harness Configuration (`stdio`)

Build `temporalgraph-server` with `mcp-stdio` and your chosen backend (e.g., `grafeo`):

```bash
cargo build --release -p temporalgraph-server --no-default-features --features grafeo,mcp-stdio
```

Add the server to your MCP client configuration (Claude Code, OpenCode, Codex, etc.):

```json
{
  "mcpServers": {
    "temporalgraph": {
      "command": "target/release/temporalgraph-server",
      "args": ["--backend", "grafeo", "mcp-stdio"],
      "env": {
        "TEMPORALGRAPH_CONFIG": "config/temporalgraph.ron",
        "OPENAI_API_KEY": "your-api-key-if-needed"
      }
    }
  }
}
```

## Streamable HTTP Transport (`/mcp/`)

`temporalgraph-server` also supports the MCP Streamable HTTP transport (replacing deprecated SSE) when built with `--features mcp-http`:

```bash
cargo build --release -p temporalgraph-server --no-default-features --features grafeo,mcp-http

# Start Streamable HTTP on 127.0.0.1:8080 mounted at /mcp (configurable via config/temporalgraph.ron or --mcp-http-path)
target/release/temporalgraph-server --backend grafeo serve --bind 127.0.0.1:8080 --mcp-http-path /mcp
```

Client configuration snippet for Streamable HTTP:

```json
{
  "mcpServers": {
    "temporalgraph": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8080/mcp/"
    }
  }
}
```

## Exposed MCP Tools

All tools require an explicit `group_id` parameter to enforce tenant/namespace isolation.

1. **`memory_add_episode`**
   - **Inputs**: `group_id` (string, required), `name` (string, required), `content` (string, required), `uuid` (optional UUID string for idempotency), `tenant_id` (optional string), `source` (optional `"text" | "message" | "json"`, defaults to `"text"`), `source_description` (optional string), `reference_time` (optional RFC 3339 timestamp).
   - **Output**: JSON `IngestResult` (`episode_uuid`, `deduplicated`, `entities_created`, `edges_created`, `edges_invalidated`).

2. **`memory_search`**
   - **Inputs**: `group_id` (string, required), `query` (string, required), `tenant_id` (optional string), `limit` (optional integer, defaults to `10`), `as_of` (optional RFC 3339), `tx_as_of` (optional RFC 3339), `center_node_uuid` (optional UUID string), `edge_names` (optional string array), `include_invalid` (optional boolean).
   - **Output**: JSON array of `ScoredFact`.

3. **`memory_entity_history`**
   - **Inputs**: `group_id` (string, required), `entity_uuid` (optional UUID string), `entity_name` (optional string — used when `entity_uuid` is omitted), `as_of` (optional RFC 3339).
   - **Output**: JSON `{ "entity": EntityNode, "edges": [EntityEdge, ...] }`.

4. **`memory_invalidate_fact`**
   - **Inputs**: `group_id` (string, required), `edge_uuid` (UUID string, required), `tenant_id` (optional string), `invalid_at` (optional RFC 3339, defaults to `Utc::now()`).
   - **Output**: JSON `{ "invalidated": true, "edge_uuid": "...", "group_id": "...", "invalid_at": "..." }`.

5. **`memory_neighbors`**
   - **Inputs**: `group_id` (string, required), `center_node_uuid` (UUID string, required), `max_hops` (optional integer, defaults to `1`; `0` = center only, `>= 1` clamped to `1..=8`), `as_of` (optional RFC 3339).
   - **Output**: JSON `Subgraph` (`group_id`, `nodes`, `edges`, `episodes`).

6. **`memory_search_nodes`**
   - **Inputs**: `group_id` (string, required), `query` (string, required), `labels` (optional string array; expanded via `OntologySchema`), `limit` (optional integer, defaults to `10`).
   - **Output**: JSON array of `NodeSearchResult`.

7. **`memory_search_episodes`**
   - **Inputs**: `group_id` (string, required), `query` (string, required), `limit` (optional integer, defaults to `10`).
   - **Output**: JSON array of `EpisodeSearchResult`.

8. **`memory_build_communities`**
   - **Inputs**: `group_ids` (string array, required).
   - **Output**: JSON `BuildCommunitiesResult` (`group_ids`, `communities_created`, `sweeps`, `converged`).

9. **`memory_update_entity`**
   - **Inputs**: `group_id` (string, required), `entity_uuid` (UUID string, required), `name`, `labels`, `summary`, `attributes` (all optional; regenerates `name_embedding` when `name` changes).
   - **Output**: JSON `EntityNode`.

10. **`memory_update_edge`**
    - **Inputs**: `group_id` (string, required), `edge_uuid` (UUID string, required), `name`, `fact`, `attributes` (all optional; regenerates `fact_embedding` when `fact` changes).
    - **Output**: JSON `EntityEdge`.

11. **`memory_delete_episode`**
    - **Inputs**: `group_id` (string, required), `episode_uuid` (UUID string, required).
    - **Output**: JSON `{ "deleted": true|false, "episode_uuid": "..." }`.

12. **`memory_delete_group`**
    - **Inputs**: `group_id` (string, required).
    - **Output**: JSON `{ "deleted": true, "group_id": "..." }`.

## Read-Only MCP Resources

- `temporalgraph://{group_id}/episodes` — lists recent episodes in `group_id`.
- `temporalgraph://{group_id}/episodes/{episode_uuid}` — fetches a single episode.
- `temporalgraph://{group_id}/entities/{entity_name}` — fetches an entity by name.

## Example JSON-RPC Messages (`stdio`)

### `initialize`

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"example-client","version":"0.1.0"}}}
```

### `tools/list`

```json
{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
```

### `tools/call` (`memory_add_episode`)

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "tools/call",
  "params": {
    "name": "memory_add_episode",
    "arguments": {
      "group_id": "acme",
      "name": "ep-1",
      "source": "message",
      "content": "Alice works at Acme.",
      "reference_time": "2024-01-15T00:00:00Z"
    }
  }
}
```

## Error Handling

Tool-level validation and backend errors return a structured `CallToolResult` error payload:

```json
{
  "error": {
    "code": "invalid_input | not_found | driver_error | llm_error | serialization_error",
    "message": "human-readable detail"
  }
}
```

- Invalid UUID or RFC 3339 timestamp parameters return `code: "invalid_input"`.
- Missing entity in `memory_entity_history` returns `code: "not_found"`.
- `group_id` scoping is enforced on every tool and resource read; querying an entity UUID from another `group_id` returns `not_found`.
