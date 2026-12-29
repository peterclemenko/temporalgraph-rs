//! Kafka event bridge (`kafka` feature) using `rdkafka`.

use std::collections::HashMap;
use std::time::Duration;

use async_trait::async_trait;
use rdkafka::Message;
use rdkafka::config::ClientConfig;
use rdkafka::consumer::{CommitMode, Consumer, StreamConsumer};
use rdkafka::message::{Header, Headers, OwnedHeaders};
use rdkafka::producer::{FutureProducer, FutureRecord};
use serde::{Deserialize, Serialize};

use crate::bridge::{InboundConsumerAdapter, InboundDelivery, OutboundPublisherAdapter};
use crate::error::EventError;
use crate::types::InboundEpisodeMessage;

/// Configuration for the Kafka event bridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KafkaConfig {
    /// Comma-separated Kafka bootstrap servers (e.g., `"127.0.0.1:9092"`).
    pub brokers: String,
    /// Consumer group ID.
    pub group_id: String,
    /// Inbound episode ingestion topics.
    pub ingest_topics: Vec<String>,
}

impl Default for KafkaConfig {
    fn default() -> Self {
        Self {
            brokers: "127.0.0.1:9092".to_string(),
            group_id: "temporalgraph-events".to_string(),
            ingest_topics: vec!["temporalgraph.episodes".to_string()],
        }
    }
}

/// Kafka outbound publisher keyed by `group_id` with W3C `traceparent` headers.
pub struct KafkaPublisher {
    producer: FutureProducer,
}

impl KafkaPublisher {
    /// Creates a new [`KafkaPublisher`].
    pub fn connect(config: &KafkaConfig) -> Result<Self, EventError> {
        let producer: FutureProducer = ClientConfig::new()
            .set("bootstrap.servers", &config.brokers)
            .set("message.timeout.ms", "5000")
            .create()
            .map_err(|e| EventError::Connection(format!("kafka producer error: {e}")))?;
        Ok(Self { producer })
    }
}

#[async_trait]
impl OutboundPublisherAdapter for KafkaPublisher {
    async fn publish(
        &self,
        key: &str,
        subject_or_topic: &str,
        headers: &HashMap<String, String>,
        payload: &[u8],
    ) -> Result<(), EventError> {
        let mut owned_headers = OwnedHeaders::new();
        for (k, v) in headers {
            owned_headers = owned_headers.insert(Header {
                key: k.as_str(),
                value: Some(v.as_str()),
            });
        }
        let record = FutureRecord::to(subject_or_topic)
            .key(key)
            .headers(owned_headers)
            .payload(payload);

        self.producer
            .send(record, Duration::from_secs(5))
            .await
            .map_err(|(e, _)| EventError::Broker(format!("kafka publish error: {e}")))?;
        Ok(())
    }

    async fn reconnect(&self) -> Result<(), EventError> {
        Ok(())
    }
}

/// Kafka consumer with `enable.auto.commit = false` that stores/commits offsets only after commit.
pub struct KafkaConsumer {
    consumer: std::sync::Arc<StreamConsumer>,
}

impl KafkaConsumer {
    /// Connects and subscribes to `config.ingest_topics`.
    pub fn connect(config: &KafkaConfig) -> Result<Self, EventError> {
        let consumer: StreamConsumer = ClientConfig::new()
            .set("bootstrap.servers", &config.brokers)
            .set("group.id", &config.group_id)
            .set("enable.auto.commit", "false")
            .set("enable.auto.offset.store", "false")
            .create()
            .map_err(|e| EventError::Connection(format!("kafka consumer error: {e}")))?;

        let topics: Vec<&str> = config.ingest_topics.iter().map(String::as_str).collect();
        consumer
            .subscribe(&topics)
            .map_err(|e| EventError::Connection(format!("kafka subscribe error: {e}")))?;

        Ok(Self {
            consumer: std::sync::Arc::new(consumer),
        })
    }
}

struct KafkaDelivery {
    consumer: std::sync::Arc<StreamConsumer>,
    topic: String,
    partition: i32,
    offset: i64,
    msg: InboundEpisodeMessage,
}

#[async_trait]
impl InboundDelivery for KafkaDelivery {
    fn message(&self) -> &InboundEpisodeMessage {
        &self.msg
    }

    async fn ack(&mut self) -> Result<(), EventError> {
        let mut tpl = rdkafka::TopicPartitionList::new();
        tpl.add_partition_offset(
            &self.topic,
            self.partition,
            rdkafka::Offset::Offset(self.offset + 1),
        )
        .map_err(|e| EventError::Broker(format!("kafka tpl error: {e}")))?;
        self.consumer
            .commit(&tpl, CommitMode::Async)
            .map_err(|e| EventError::Broker(format!("kafka commit offset error: {e}")))?;
        Ok(())
    }

    async fn nack(&mut self, _reason: &str) -> Result<(), EventError> {
        Ok(())
    }
}

#[async_trait]
impl InboundConsumerAdapter for KafkaConsumer {
    async fn next_delivery(&mut self) -> Result<Option<Box<dyn InboundDelivery>>, EventError> {
        match self.consumer.recv().await {
            Ok(borrowed) => {
                let mut headers = HashMap::new();
                if let Some(hdrs) = borrowed.headers() {
                    for h in hdrs.iter() {
                        if let Some(val) = h.value {
                            if let Ok(s) = std::str::from_utf8(val) {
                                headers.insert(h.key.to_string(), s.to_string());
                            }
                        }
                    }
                }
                let payload = borrowed.payload().unwrap_or_default().to_vec();
                let topic = borrowed.topic().to_string();
                let partition = borrowed.partition();
                let offset = borrowed.offset();
                Ok(Some(Box::new(KafkaDelivery {
                    consumer: self.consumer.clone(),
                    topic: topic.clone(),
                    partition,
                    offset,
                    msg: InboundEpisodeMessage {
                        subject_or_topic: topic,
                        headers,
                        payload,
                    },
                })))
            }
            Err(e) => Err(EventError::Connection(format!("kafka recv error: {e}"))),
        }
    }

    async fn reconnect(&mut self) -> Result<(), EventError> {
        Ok(())
    }
}
