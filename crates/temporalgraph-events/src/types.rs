use std::collections::HashMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use temporalgraph_core::{EpisodeInput, EpisodeSource};
use uuid::Uuid;

use crate::error::EventError;

/// Standard W3C Trace Context header name.
pub const TRACEPARENT_HEADER: &str = "traceparent";
/// Idempotency key header name.
pub const IDEMPOTENCY_KEY_HEADER: &str = "idempotency-key";
/// Group identifier header name.
pub const GROUP_ID_HEADER: &str = "x-group-id";

/// Canonical outbound event kinds emitted by `temporalgraph-events`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EventKind {
    #[serde(rename = "episode.ingested")]
    EpisodeIngested,
    #[serde(rename = "episode.deleted")]
    EpisodeDeleted,
    #[serde(rename = "entity.upserted")]
    EntityUpserted,
    #[serde(rename = "entity.updated")]
    EntityUpdated,
    #[serde(rename = "edge.invalidated")]
    EdgeInvalidated,
    #[serde(rename = "edge.updated")]
    EdgeUpdated,
    #[serde(rename = "fact.expired")]
    FactExpired,
    #[serde(rename = "community.built")]
    CommunityBuilt,
}

impl EventKind {
    /// Returns the dot-delimited event name.
    pub fn as_str(&self) -> &'static str {
        match self {
            EventKind::EpisodeIngested => "episode.ingested",
            EventKind::EpisodeDeleted => "episode.deleted",
            EventKind::EntityUpserted => "entity.upserted",
            EventKind::EntityUpdated => "entity.updated",
            EventKind::EdgeInvalidated => "edge.invalidated",
            EventKind::EdgeUpdated => "edge.updated",
            EventKind::FactExpired => "fact.expired",
            EventKind::CommunityBuilt => "community.built",
        }
    }
}

/// Raw inbound message received from a broker consumer.
#[derive(Debug, Clone)]
pub struct InboundEpisodeMessage {
    /// Subject (NATS) or topic (MQTT/Kafka) the message arrived on.
    pub subject_or_topic: String,
    /// Message headers (keys matched case-insensitively).
    pub headers: HashMap<String, String>,
    /// Raw JSON payload bytes.
    pub payload: Vec<u8>,
}

impl InboundEpisodeMessage {
    /// Looks up a header case-insensitively.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Returns the W3C `traceparent` header if present.
    pub fn traceparent(&self) -> Option<&str> {
        self.header(TRACEPARENT_HEADER)
    }
}

/// JSON payload schema for inbound episode ingestion events.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InboundEpisodePayload {
    #[serde(default)]
    pub uuid: Option<Uuid>,
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub group_id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub source: Option<EpisodeSource>,
    #[serde(default)]
    pub source_description: Option<String>,
    pub content: String,
    #[serde(default)]
    pub reference_time: Option<DateTime<Utc>>,
}

/// Extracts `EpisodeInput` and optional `traceparent` from an [`InboundEpisodeMessage`].
pub fn parse_inbound_episode(
    msg: &InboundEpisodeMessage,
) -> Result<(EpisodeInput, Option<String>), EventError> {
    let payload: InboundEpisodePayload = serde_json::from_slice(&msg.payload)?;

    let group_id = payload
        .group_id
        .filter(|s| !s.trim().is_empty())
        .or_else(|| msg.header(GROUP_ID_HEADER).map(str::to_string))
        .or_else(|| infer_group_from_subject(&msg.subject_or_topic))
        .ok_or_else(|| {
            EventError::InvalidMessage(
                "missing group_id in payload, x-group-id header, or subject/topic".to_string(),
            )
        })?;

    let header_uuid = match msg.header(IDEMPOTENCY_KEY_HEADER) {
        Some(raw) => Some(Uuid::parse_str(raw.trim()).map_err(|e| {
            EventError::InvalidMessage(format!("invalid idempotency-key UUID '{raw}': {e}"))
        })?),
        None => None,
    };

    let uuid = match (header_uuid, payload.uuid) {
        (Some(h), Some(b)) if h != b => {
            return Err(EventError::InvalidMessage(
                "idempotency-key header does not match payload uuid".to_string(),
            ));
        }
        (Some(h), _) => Some(h),
        (None, b) => b,
    };

    let input = EpisodeInput {
        uuid,
        tenant_id: payload.tenant_id,
        group_id,
        name: payload.name,
        source: payload.source.unwrap_or(EpisodeSource::Message),
        source_description: payload.source_description.unwrap_or_default(),
        content: payload.content,
        reference_time: payload.reference_time.unwrap_or_else(Utc::now),
    };

    Ok((input, msg.traceparent().map(str::to_string)))
}

fn infer_group_from_subject(subject: &str) -> Option<String> {
    // Supports patterns like `temporalgraph.episodes.<group_id>` or `temporalgraph/episodes/<group_id>`.
    let sep = if subject.contains('/') { '/' } else { '.' };
    let parts: Vec<&str> = subject.split(sep).filter(|s| !s.is_empty()).collect();
    if parts.len() >= 3 && parts[parts.len() - 2] == "episodes" {
        Some(parts[parts.len() - 1].to_string())
    } else {
        None
    }
}

/// Outbound domain event emitted after graph state changes are committed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutboundEvent {
    pub event_id: Uuid,
    pub kind: EventKind,
    pub group_id: String,
    pub occurred_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub traceparent: Option<String>,
    pub payload: serde_json::Value,
}

impl OutboundEvent {
    /// Creates a new [`OutboundEvent`], generating a valid W3C `traceparent` if none was supplied.
    pub fn new(
        kind: EventKind,
        group_id: impl Into<String>,
        payload: serde_json::Value,
        traceparent: Option<String>,
    ) -> Self {
        Self {
            event_id: Uuid::new_v4(),
            kind,
            group_id: group_id.into(),
            occurred_at: Utc::now(),
            traceparent: Some(traceparent.unwrap_or_else(generate_traceparent)),
            payload,
        }
    }

    /// Builds outbound broker headers propagating `traceparent` and `x-group-id`.
    pub fn headers(&self) -> HashMap<String, String> {
        let mut h = HashMap::new();
        h.insert(GROUP_ID_HEADER.to_string(), self.group_id.clone());
        if let Some(tp) = &self.traceparent {
            h.insert(TRACEPARENT_HEADER.to_string(), tp.clone());
        }
        h
    }
}

/// Generates a W3C Trace Context `traceparent` header (`00-<trace_id>-<span_id>-01`).
pub fn generate_traceparent() -> String {
    let trace_id = Uuid::new_v4().simple().to_string();
    let span_uuid = Uuid::new_v4();
    let span_bytes = &span_uuid.as_bytes()[..8];
    let mut span_hex = String::with_capacity(16);
    for b in span_bytes {
        use std::fmt::Write;
        let _ = write!(&mut span_hex, "{b:02x}");
    }
    format!("00-{trace_id}-{span_hex}-01")
}
