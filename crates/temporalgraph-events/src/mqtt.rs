//! MQTT event bridge (`mqtt` feature) using `rumqttc`.

use std::collections::HashMap;
use std::time::Duration;

use async_trait::async_trait;
use rumqttc::{AsyncClient, Event, EventLoop, Incoming, MqttOptions, Publish, QoS};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::bridge::{InboundConsumerAdapter, InboundDelivery, OutboundPublisherAdapter};
use crate::error::EventError;
use crate::types::InboundEpisodeMessage;

/// Configuration for the MQTT event bridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MqttConfig {
    /// MQTT broker host.
    pub host: String,
    /// MQTT broker port (default `1883`).
    pub port: u16,
    /// Client ID.
    pub client_id: String,
    /// Topic filter for inbound episode ingestion (e.g., `"temporalgraph/episodes/+"`).
    pub ingest_topic: String,
}

impl Default for MqttConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 1883,
            client_id: "temporalgraph-events".to_string(),
            ingest_topic: "temporalgraph/episodes/+".to_string(),
        }
    }
}

/// MQTT outbound publisher implementing [`OutboundPublisherAdapter`].
pub struct MqttPublisher {
    client: AsyncClient,
}

impl MqttPublisher {
    /// Creates an MQTT client and spawns its background `EventLoop` driver task.
    pub fn connect(config: &MqttConfig) -> Self {
        let mut opts = MqttOptions::new(&config.client_id, &config.host, config.port);
        opts.set_keep_alive(Duration::from_secs(30));
        let (client, mut eventloop) = AsyncClient::new(opts, 64);
        tokio::spawn(async move {
            loop {
                if let Err(err) = eventloop.poll().await {
                    tracing::warn!(error = %err, "mqtt publisher eventloop error");
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            }
        });
        Self { client }
    }
}

#[async_trait]
impl OutboundPublisherAdapter for MqttPublisher {
    async fn publish(
        &self,
        _key: &str,
        subject_or_topic: &str,
        headers: &HashMap<String, String>,
        payload: &[u8],
    ) -> Result<(), EventError> {
        let topic = subject_or_topic.replace('.', "/");
        // Wrap payload with propagated traceparent/headers in JSON envelope if JSON,
        // or publish raw bytes directly.
        let envelope = serde_json::json!({
            "headers": headers,
            "data": serde_json::from_slice::<serde_json::Value>(payload)
                .unwrap_or_else(|_| serde_json::Value::String(String::from_utf8_lossy(payload).to_string())),
        });
        let bytes = serde_json::to_vec(&envelope)?;
        self.client
            .publish(topic, QoS::AtLeastOnce, false, bytes)
            .await
            .map_err(|e| EventError::Broker(format!("mqtt publish error: {e}")))?;
        Ok(())
    }

    async fn reconnect(&self) -> Result<(), EventError> {
        Ok(())
    }
}

struct MqttDelivery {
    client: AsyncClient,
    publish: Option<Publish>,
    msg: InboundEpisodeMessage,
}

#[async_trait]
impl InboundDelivery for MqttDelivery {
    fn message(&self) -> &InboundEpisodeMessage {
        &self.msg
    }

    async fn ack(&mut self) -> Result<(), EventError> {
        if let Some(p) = self.publish.take() {
            self.client
                .ack(&p)
                .await
                .map_err(|e| EventError::Broker(format!("mqtt ack error: {e}")))?;
        }
        Ok(())
    }

    async fn nack(&mut self, _reason: &str) -> Result<(), EventError> {
        // Leave unacknowledged so QoS 1 redelivers on reconnect.
        self.publish.take();
        Ok(())
    }
}

/// MQTT consumer with `manual_acks` enabled so QoS 1 PUBACKs are sent only after commit.
pub struct MqttConsumer {
    config: MqttConfig,
    client: AsyncClient,
    eventloop: Mutex<EventLoop>,
}

impl MqttConsumer {
    /// Connects and subscribes to `config.ingest_topic` with `manual_acks = true`.
    pub async fn connect(config: MqttConfig) -> Result<Self, EventError> {
        let mut opts = MqttOptions::new(&config.client_id, &config.host, config.port);
        opts.set_keep_alive(Duration::from_secs(30));
        opts.set_manual_acks(true);
        let (client, eventloop) = AsyncClient::new(opts, 64);
        client
            .subscribe(&config.ingest_topic, QoS::AtLeastOnce)
            .await
            .map_err(|e| EventError::Connection(format!("mqtt subscribe error: {e}")))?;
        Ok(Self {
            config,
            client,
            eventloop: Mutex::new(eventloop),
        })
    }
}

#[async_trait]
impl InboundConsumerAdapter for MqttConsumer {
    async fn next_delivery(&mut self) -> Result<Option<Box<dyn InboundDelivery>>, EventError> {
        let mut eventloop = self.eventloop.lock().await;
        loop {
            match eventloop.poll().await {
                Ok(Event::Incoming(Incoming::Publish(p))) => {
                    let msg = InboundEpisodeMessage {
                        subject_or_topic: p.topic.clone(),
                        headers: HashMap::new(),
                        payload: p.payload.to_vec(),
                    };
                    return Ok(Some(Box::new(MqttDelivery {
                        client: self.client.clone(),
                        publish: Some(p),
                        msg,
                    })));
                }
                Ok(_) => continue,
                Err(err) => {
                    return Err(EventError::Connection(format!("mqtt poll error: {err}")));
                }
            }
        }
    }

    async fn reconnect(&mut self) -> Result<(), EventError> {
        self.client
            .subscribe(&self.config.ingest_topic, QoS::AtLeastOnce)
            .await
            .map_err(|e| EventError::Connection(format!("mqtt resubscribe error: {e}")))?;
        Ok(())
    }
}
