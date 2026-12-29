//! NATS / JetStream event bridge (`nats` feature).

use std::collections::HashMap;
use std::str::FromStr;

use async_nats::header::{HeaderMap, HeaderName, HeaderValue};
use async_nats::jetstream;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::bridge::{InboundConsumerAdapter, InboundDelivery, OutboundPublisherAdapter};
use crate::error::EventError;
use crate::types::InboundEpisodeMessage;

/// Configuration for the NATS event bridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NatsConfig {
    /// NATS server URL (e.g., `"nats://127.0.0.1:4222"`).
    pub url: String,
    /// Subject pattern for inbound episode ingestion (e.g., `"temporalgraph.episodes.*"`).
    pub ingest_subject: String,
}

impl Default for NatsConfig {
    fn default() -> Self {
        Self {
            url: "nats://127.0.0.1:4222".to_string(),
            ingest_subject: "temporalgraph.episodes.*".to_string(),
        }
    }
}

/// NATS outbound publisher implementing [`OutboundPublisherAdapter`].
pub struct NatsPublisher {
    url: String,
    client: Mutex<async_nats::Client>,
}

impl NatsPublisher {
    /// Connects to NATS at `url`.
    pub async fn connect(url: impl Into<String>) -> Result<Self, EventError> {
        let url = url.into();
        let client = async_nats::connect(&url)
            .await
            .map_err(|e| EventError::Connection(format!("nats connect error: {e}")))?;
        Ok(Self {
            url,
            client: Mutex::new(client),
        })
    }
}

#[async_trait]
impl OutboundPublisherAdapter for NatsPublisher {
    async fn publish(
        &self,
        _key: &str,
        subject_or_topic: &str,
        headers: &HashMap<String, String>,
        payload: &[u8],
    ) -> Result<(), EventError> {
        let mut nats_headers = HeaderMap::new();
        for (k, v) in headers {
            if let (Ok(name), Ok(val)) = (HeaderName::from_str(k), HeaderValue::from_str(v)) {
                nats_headers.insert(name, val);
            }
        }
        let client = self.client.lock().await;
        client
            .publish_with_headers(
                subject_or_topic.to_string(),
                nats_headers,
                payload.to_vec().into(),
            )
            .await
            .map_err(|e| EventError::Broker(format!("nats publish error: {e}")))?;
        Ok(())
    }

    async fn reconnect(&self) -> Result<(), EventError> {
        let new_client = async_nats::connect(&self.url)
            .await
            .map_err(|e| EventError::Connection(format!("nats reconnect error: {e}")))?;
        *self.client.lock().await = new_client;
        Ok(())
    }
}

/// JetStream message delivery that acknowledges only after [`InboundDelivery::ack`].
pub struct NatsJetStreamDelivery {
    inner: Option<jetstream::Message>,
    msg: InboundEpisodeMessage,
}

#[async_trait]
impl InboundDelivery for NatsJetStreamDelivery {
    fn message(&self) -> &InboundEpisodeMessage {
        &self.msg
    }

    async fn ack(&mut self) -> Result<(), EventError> {
        if let Some(m) = self.inner.take() {
            m.ack()
                .await
                .map_err(|e| EventError::Broker(format!("nats jetstream ack error: {e}")))?;
        }
        Ok(())
    }

    async fn nack(&mut self, _reason: &str) -> Result<(), EventError> {
        if let Some(m) = self.inner.take() {
            m.ack_with(jetstream::AckKind::Nak(None))
                .await
                .map_err(|e| EventError::Broker(format!("nats jetstream nak error: {e}")))?;
        }
        Ok(())
    }
}

/// NATS core subscriber implementing [`InboundConsumerAdapter`].
pub struct NatsSubscriber {
    config: NatsConfig,
    subscriber: async_nats::Subscriber,
}

impl NatsSubscriber {
    /// Connects and subscribes to `config.ingest_subject`.
    pub async fn connect(config: NatsConfig) -> Result<Self, EventError> {
        let client = async_nats::connect(&config.url)
            .await
            .map_err(|e| EventError::Connection(format!("nats connect error: {e}")))?;
        let subscriber = client
            .subscribe(config.ingest_subject.clone())
            .await
            .map_err(|e| EventError::Connection(format!("nats subscribe error: {e}")))?;
        Ok(Self { config, subscriber })
    }
}

struct NatsCoreDelivery {
    msg: InboundEpisodeMessage,
}

#[async_trait]
impl InboundDelivery for NatsCoreDelivery {
    fn message(&self) -> &InboundEpisodeMessage {
        &self.msg
    }

    async fn ack(&mut self) -> Result<(), EventError> {
        Ok(())
    }

    async fn nack(&mut self, _reason: &str) -> Result<(), EventError> {
        Ok(())
    }
}

#[async_trait]
impl InboundConsumerAdapter for NatsSubscriber {
    async fn next_delivery(&mut self) -> Result<Option<Box<dyn InboundDelivery>>, EventError> {
        use futures_util::StreamExt;
        match self.subscriber.next().await {
            Some(m) => {
                let mut headers = HashMap::new();
                if let Some(hdrs) = m.headers {
                    for (k, v) in hdrs.iter() {
                        if let Some(first) = v.first() {
                            headers.insert(k.to_string(), first.to_string());
                        }
                    }
                }
                Ok(Some(Box::new(NatsCoreDelivery {
                    msg: InboundEpisodeMessage {
                        subject_or_topic: m.subject.to_string(),
                        headers,
                        payload: m.payload.to_vec(),
                    },
                })))
            }
            None => Ok(None),
        }
    }

    async fn reconnect(&mut self) -> Result<(), EventError> {
        let client = async_nats::connect(&self.config.url)
            .await
            .map_err(|e| EventError::Connection(format!("nats reconnect error: {e}")))?;
        self.subscriber = client
            .subscribe(self.config.ingest_subject.clone())
            .await
            .map_err(|e| EventError::Connection(format!("nats resubscribe error: {e}")))?;
        Ok(())
    }
}
