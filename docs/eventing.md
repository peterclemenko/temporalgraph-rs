# Event-Driven Ingestion & Outbound Events (`temporalgraph-events`)

`temporalgraph-events` bridges inbound message brokers (NATS, MQTT, Kafka) into `TemporalEngine` and emits post-commit domain events keyed by `group_id` with W3C Trace Context propagation.

## Feature Flags & Building

In `temporalgraph-events`:
- `nats` (`async-nats`)
- `mqtt` (`rumqttc`)
- `kafka` (`rdkafka` — requires `cmake` at build time, provided by `nix develop`)
- `all-brokers` (`nats`, `mqtt`, `kafka`)

In `temporalgraph-server`:
- `events-nats`, `events-mqtt`, `events-kafka`, `events-all`

```bash
# Run broker-independent bridge tests with all broker adapters compiled (inside Nix devshell)
nix develop --command cargo test -p temporalgraph-events --features all-brokers

# Start temporalgraph-server as a standalone event bridge worker
cargo run -p temporalgraph-server --features grafeo,events-nats -- events --broker nats
```

## Configuration (`config/temporalgraph.ron`)

```ron
events: (
    topic_prefix: "temporalgraph",
    max_in_flight: 64,
    nats_url: Some("nats://127.0.0.1:4222"),
    nats_ingest_subject: "temporalgraph.episodes.*",
    mqtt_host: Some("127.0.0.1"),
    mqtt_port: Some(1883),
    mqtt_ingest_topic: "temporalgraph/episodes/+",
    kafka_brokers: Some("127.0.0.1:9092"),
    kafka_group_id: "temporalgraph-events",
    kafka_ingest_topics: ["temporalgraph.episodes"],
)
```

## Inbound Message & `group_id` / Idempotency Resolution

`parse_inbound_episode` extracts `InboundEpisodePayload` from JSON bytes and resolves:
- **`group_id`**: `payload.group_id` -> `x-group-id` header -> inferred from subject/topic suffix (`temporalgraph.episodes.<group_id>` or `temporalgraph/episodes/<group_id>`). Missing all three returns `EventError::InvalidMessage`.
- **Idempotency UUID**: `idempotency-key` header (UUID) or `payload.uuid`. If both are present and differ, returns `EventError::InvalidMessage`.
- **W3C `traceparent`**: extracted case-insensitively from the `traceparent` header.

```json
{
  "uuid": "11111111-1111-4111-8111-111111111111",
  "tenant_id": "tenant-1",
  "group_id": "acme",
  "name": "ep-from-broker",
  "source": "message",
  "source_description": "nats",
  "content": "Alice works at Acme.",
  "reference_time": "2024-01-15T00:00:00Z"
}
```

## Outbound Event Envelope & Post-Commit Guarantees

`EventBridge::process_delivery` enforces strict post-commit ordering:
1. Acquire a backpressure permit from the `tokio::sync::Semaphore` (`config.max_in_flight`).
2. Parse `InboundEpisodeMessage` (on parse failure, `delivery.nack(...)` is called).
3. Commit via `TemporalEngine::ingest_episode` (on engine error, `delivery.nack(...)` is called without advancing offsets).
4. Call `delivery.ack()` **only after commit succeeds**.
5. Emit `episode.ingested` to `{topic_prefix}.episode.ingested`, and if `result.edges_invalidated > 0`, emit `edge.invalidated` to `{topic_prefix}.edge.invalidated`.

Defined `EventKind` values:
- `"episode.ingested"` (`EventKind::EpisodeIngested`)
- `"episode.deleted"` (`EventKind::EpisodeDeleted`)
- `"entity.upserted"` (`EventKind::EntityUpserted`)
- `"entity.updated"` (`EventKind::EntityUpdated`)
- `"edge.invalidated"` (`EventKind::EdgeInvalidated`)
- `"edge.updated"` (`EventKind::EdgeUpdated`)
- `"fact.expired"` (`EventKind::FactExpired`)
- `"community.built"` (`EventKind::CommunityBuilt`)

Example `OutboundEvent` JSON envelope:

```json
{
  "event_id": "44444444-4444-4444-8444-444444444444",
  "kind": "episode.ingested",
  "group_id": "acme",
  "occurred_at": "2024-01-15T00:00:01Z",
  "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
  "payload": {
    "episode_uuid": "11111111-1111-4111-8111-111111111111",
    "deduplicated": false,
    "entities_created": 2,
    "edges_created": 1,
    "edges_invalidated": 0
  }
}
```

Outbound broker headers always include:
- `x-group-id`: `event.group_id`
- `traceparent`: propagated inbound `traceparent` or freshly generated W3C `00-<trace_id>-<span_id>-01` via `generate_traceparent()`.

## Backpressure, Reconnects, and Replay

- **Backpressure**: `EventBridgeConfig::max_in_flight` (default `64`) bounds concurrent `process_delivery` tasks via `Semaphore`.
- **Reconnects**: `EventBridgeConfig::max_reconnect_attempts` (default `3`) and `reconnect_backoff_ms` (default `100`) control `InboundConsumerAdapter::reconnect()` retries on transient broker errors.
- **Replay & Idempotency**: Re-delivering a message with the same `uuid` / `idempotency-key` is safely deduplicated by `TemporalEngine::ingest_episode` (`deduplicated: true`, no duplicate edges).

## OpenTelemetry Logs & Tracing

`temporalgraph-server` bridges `tracing` spans (`tracing-opentelemetry`) and `tracing` events (`OpenTelemetryTracingBridge`) to OTLP gRPC (`opentelemetry-otlp`), correlating `trace_id`/`span_id` and `group_id` across `TemporalEngine` and `EventBridge`:

- `OTEL_EXPORTER_OTLP_ENDPOINT` (or `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` / `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`): enables OTLP gRPC trace + log export (default endpoint `http://127.0.0.1:4317` when `telemetry.enable_otlp: true` in `config/temporalgraph.ron`).
- `OTEL_SERVICE_NAME`: overrides `telemetry.service_name`.
- `RUST_LOG`: controls log filter level (default `info`).
- **Ordered Shutdown**: `TelemetryGuard` runs `force_flush()` followed by `shutdown()` on the logger and tracer providers on exit (including `Drop` / signal shutdown) so tail logs and spans are not lost.
