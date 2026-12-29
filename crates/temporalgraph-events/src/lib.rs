//! Event-driven broker bridges for [`TemporalEngine`] with feature-gated
//! `nats`, `mqtt`, and `kafka` adapters.
//!
//! - Inbound consumers extract `group_id`, idempotency keys, and W3C `traceparent` headers,
//!   call `TemporalEngine::ingest_episode`, and acknowledge / store offsets only after commit.
//! - Outbound publishers emit `episode.ingested`, `entity.upserted`, `edge.invalidated`, and
//!   `fact.expired` keyed by `group_id` with propagated W3C `traceparent` headers.

pub mod bridge;
pub mod error;
pub mod types;

#[cfg(feature = "nats")]
pub mod nats;

#[cfg(feature = "mqtt")]
pub mod mqtt;

#[cfg(feature = "kafka")]
pub mod kafka;

pub use bridge::{
    EventBridge, EventBridgeConfig, InboundConsumerAdapter, InboundDelivery,
    OutboundPublisherAdapter,
};
pub use error::EventError;
pub use types::{
    EventKind, GROUP_ID_HEADER, IDEMPOTENCY_KEY_HEADER, InboundEpisodeMessage,
    InboundEpisodePayload, OutboundEvent, TRACEPARENT_HEADER, generate_traceparent,
    parse_inbound_episode,
};
