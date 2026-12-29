use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use temporalgraph_core::{GraphDriver, IngestResult, LlmClient, TemporalEngine};
use tokio::sync::{Semaphore, watch};

use crate::error::EventError;
use crate::types::{EventKind, InboundEpisodeMessage, OutboundEvent, parse_inbound_episode};

/// A single broker message delivery that must be explicitly acknowledged after commit.
#[async_trait]
pub trait InboundDelivery: Send + Sync {
    /// Returns the underlying [`InboundEpisodeMessage`].
    fn message(&self) -> &InboundEpisodeMessage;

    /// Acknowledges / stores offsets for the delivery after successful engine commit.
    async fn ack(&mut self) -> Result<(), EventError>;

    /// Negatively acknowledges a failed delivery without advancing committed offsets.
    async fn nack(&mut self, reason: &str) -> Result<(), EventError>;
}

/// Trait-abstracted inbound consumer for episode ingestion.
#[async_trait]
pub trait InboundConsumerAdapter: Send + Sync {
    /// Receives the next pending delivery, or `Ok(None)` when the stream has ended cleanly.
    async fn next_delivery(&mut self) -> Result<Option<Box<dyn InboundDelivery>>, EventError>;

    /// Attempts to re-establish the broker connection after a transient failure.
    async fn reconnect(&mut self) -> Result<(), EventError>;
}

/// Trait-abstracted outbound publisher for domain events keyed by `group_id`.
#[async_trait]
pub trait OutboundPublisherAdapter: Send + Sync {
    /// Publishes an encoded event keyed by `key` (`group_id`) with propagated headers.
    async fn publish(
        &self,
        key: &str,
        subject_or_topic: &str,
        headers: &HashMap<String, String>,
        payload: &[u8],
    ) -> Result<(), EventError>;

    /// Attempts to re-establish the outbound broker connection.
    async fn reconnect(&self) -> Result<(), EventError>;
}

/// Configuration for [`EventBridge`].
#[derive(Debug, Clone)]
pub struct EventBridgeConfig {
    /// Prefix for outbound subjects/topics (e.g., `"temporalgraph"` -> `temporalgraph.episode.ingested`).
    pub topic_prefix: String,
    /// Maximum concurrent in-flight deliveries (backpressure bound).
    pub max_in_flight: usize,
    /// Maximum consecutive reconnect attempts on transient consumer errors.
    pub max_reconnect_attempts: u32,
    /// Delay between reconnect attempts in milliseconds.
    pub reconnect_backoff_ms: u64,
}

impl Default for EventBridgeConfig {
    fn default() -> Self {
        Self {
            topic_prefix: "temporalgraph".to_string(),
            max_in_flight: 64,
            max_reconnect_attempts: 3,
            reconnect_backoff_ms: 100,
        }
    }
}

/// Bridges inbound episode messages to [`TemporalEngine`] and emits outbound domain events.
pub struct EventBridge<
    D: GraphDriver + 'static,
    L: LlmClient + 'static,
    P: OutboundPublisherAdapter,
> {
    engine: Arc<TemporalEngine<D, L>>,
    publisher: Arc<P>,
    config: EventBridgeConfig,
    in_flight_sem: Arc<Semaphore>,
}

impl<D: GraphDriver + 'static, L: LlmClient + 'static, P: OutboundPublisherAdapter>
    EventBridge<D, L, P>
{
    /// Creates a new [`EventBridge`] with bounded concurrency (`config.max_in_flight`).
    pub fn new(
        engine: Arc<TemporalEngine<D, L>>,
        publisher: Arc<P>,
        config: EventBridgeConfig,
    ) -> Self {
        let permits = config.max_in_flight.max(1);
        Self {
            engine,
            publisher,
            config,
            in_flight_sem: Arc::new(Semaphore::new(permits)),
        }
    }

    /// Returns the number of currently available backpressure permits.
    pub fn available_permits(&self) -> usize {
        self.in_flight_sem.available_permits()
    }

    /// Processes a single inbound delivery:
    /// 1. Acquires a backpressure permit.
    /// 2. Parses `group_id` + idempotency key + W3C `traceparent`.
    /// 3. Calls `TemporalEngine::ingest_episode`.
    /// 4. Calls `delivery.ack()` ONLY after commit succeeds (or `delivery.nack()` on error).
    /// 5. Publishes `episode.ingested` (and `edge.invalidated` if any edges were invalidated).
    pub async fn process_delivery(
        &self,
        mut delivery: Box<dyn InboundDelivery>,
    ) -> Result<IngestResult, EventError> {
        let _permit = self
            .in_flight_sem
            .acquire()
            .await
            .map_err(|e| EventError::Broker(format!("backpressure semaphore closed: {e}")))?;

        let (input, traceparent) = match parse_inbound_episode(delivery.message()) {
            Ok(parsed) => parsed,
            Err(err) => {
                let _ = delivery.nack(&err.to_string()).await;
                return Err(err);
            }
        };

        let group_id = input.group_id.clone();
        let result = match self.engine.ingest_episode(input).await {
            Ok(res) => res,
            Err(err) => {
                let _ = delivery.nack(&err.to_string()).await;
                return Err(EventError::Engine(err));
            }
        };

        // Ack / store offset ONLY after engine commit succeeded.
        delivery.ack().await?;

        self.emit_event(
            EventKind::EpisodeIngested,
            &group_id,
            serde_json::to_value(&result)?,
            traceparent.clone(),
        )
        .await?;

        if result.edges_invalidated > 0 {
            self.emit_event(
                EventKind::EdgeInvalidated,
                &group_id,
                serde_json::json!({
                    "episode_uuid": result.episode_uuid,
                    "edges_invalidated": result.edges_invalidated,
                }),
                traceparent,
            )
            .await?;
        }

        Ok(result)
    }

    /// Emits an [`OutboundEvent`] keyed by `group_id` with propagated W3C `traceparent` headers.
    pub async fn emit_event(
        &self,
        kind: EventKind,
        group_id: &str,
        payload: serde_json::Value,
        traceparent: Option<String>,
    ) -> Result<(), EventError> {
        let event = OutboundEvent::new(kind, group_id, payload, traceparent);
        let subject = format!("{}.{}", self.config.topic_prefix, kind.as_str());
        let headers = event.headers();
        let bytes = serde_json::to_vec(&event)?;
        self.publisher
            .publish(group_id, &subject, &headers, &bytes)
            .await?;
        tracing::info!(
            group_id = %group_id,
            event_type = %kind.as_str(),
            event_id = %event.event_id,
            "outbound event emitted"
        );
        Ok(())
    }

    /// Runs the consumer loop until `shutdown` signals `true` or the stream ends,
    /// reconnecting with bounded backoff on transient [`EventError::Connection`] failures.
    pub async fn run_consumer_loop<C: InboundConsumerAdapter>(
        &self,
        consumer: &mut C,
        mut shutdown: watch::Receiver<bool>,
    ) -> Result<usize, EventError> {
        let mut processed = 0usize;
        let mut reconnect_attempts = 0u32;

        loop {
            if *shutdown.borrow() {
                break;
            }

            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                next = consumer.next_delivery() => {
                    match next {
                        Ok(Some(delivery)) => {
                            reconnect_attempts = 0;
                            self.process_delivery(delivery).await?;
                            processed += 1;
                        }
                        Ok(None) => break,
                        Err(EventError::Connection(msg)) => {
                            reconnect_attempts += 1;
                            if reconnect_attempts > self.config.max_reconnect_attempts {
                                return Err(EventError::Connection(format!(
                                    "exhausted {} reconnect attempts: {msg}",
                                    self.config.max_reconnect_attempts
                                )));
                            }
                            tracing::warn!(
                                attempt = reconnect_attempts,
                                max = self.config.max_reconnect_attempts,
                                "broker connection lost, reconnecting: {msg}"
                            );
                            tokio::time::sleep(Duration::from_millis(self.config.reconnect_backoff_ms)).await;
                            consumer.reconnect().await?;
                        }
                        Err(other) => return Err(other),
                    }
                }
            }
        }

        Ok(processed)
    }
}
