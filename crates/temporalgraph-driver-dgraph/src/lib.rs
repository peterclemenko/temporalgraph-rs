//! Dgraph gRPC [`GraphDriver`] implementation using `tonic` + `prost` and DQL.
//!
//! Maps `temporalgraph-core` nodes, edges, mutations, and queries directly to Dgraph's
//! native DQL schema, JSON mutations, and parameterized DQL queries without Cypher assumptions.

pub mod proto;

use std::collections::{BTreeSet, HashMap};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use temporalgraph_core::{
    CommunityNode, CoreError, DriverCapabilities, EntityEdge, EntityNode, EpisodeSource,
    EpisodicEdge, EpisodicNode, GraphDriver, Subgraph,
};
use tonic::client::Grpc;
use tonic::transport::{Channel, Endpoint};
use uuid::Uuid;

use crate::proto::{Check, Mutation, Operation, Payload, ProstCodec, Request, Response, Version};

/// DQL schema installed by [`DgraphDriver::ensure_schema`].
pub const DGRAPH_SCHEMA: &str = r#"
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
"#;

/// Configuration for connecting to a Dgraph Alpha gRPC endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DgraphConfig {
    /// gRPC endpoint URL (e.g., `"http://127.0.0.1:9080"`).
    pub endpoint: String,
}

impl Default for DgraphConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:9080".to_string(),
        }
    }
}

/// Dgraph [`GraphDriver`] backed by `tonic::transport::Channel` and DQL.
pub struct DgraphDriver {
    channel: Channel,
    config: DgraphConfig,
}

impl DgraphDriver {
    /// Connects lazily or eagerly to a Dgraph Alpha gRPC endpoint.
    pub async fn connect(config: DgraphConfig) -> Result<Self, CoreError> {
        let endpoint = Endpoint::from_shared(config.endpoint.clone())
            .map_err(|e| CoreError::Driver(format!("invalid dgraph endpoint: {e}")))?;
        let channel = endpoint
            .connect()
            .await
            .map_err(|e| CoreError::Driver(format!("dgraph connect error: {e}")))?;
        Ok(Self { channel, config })
    }

    /// Returns the configured endpoint URL.
    pub fn endpoint(&self) -> &str {
        &self.config.endpoint
    }

    /// Installs the `temporalgraph` DQL schema via `/api.Dgraph/Alter`.
    ///
    /// Retries briefly if Dgraph reports pending transactions from concurrent operations.
    pub async fn ensure_schema(&self) -> Result<(), CoreError> {
        let mut last_err = None;
        for attempt in 0..15 {
            let mut grpc = Grpc::new(self.channel.clone());
            grpc.ready()
                .await
                .map_err(|e| CoreError::Driver(format!("dgraph grpc ready error: {e}")))?;
            let path = tonic::codegen::http::uri::PathAndQuery::from_static("/api.Dgraph/Alter");
            let codec: ProstCodec<Operation, Payload> = ProstCodec::default();
            let op = Operation {
                schema: DGRAPH_SCHEMA.to_string(),
                ..Default::default()
            };
            match grpc.unary(tonic::Request::new(op), path, codec).await {
                Ok(_) => return Ok(()),
                Err(e) => {
                    let msg = e.to_string();
                    if (msg.contains("Pending transactions found") || msg.contains("Please retry"))
                        && attempt < 14
                    {
                        last_err = Some(e);
                        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                        continue;
                    }
                    return Err(CoreError::Driver(format!("dgraph alter schema error: {e}")));
                }
            }
        }
        Err(CoreError::Driver(format!(
            "dgraph alter schema error after retries: {}",
            last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "unknown".to_string())
        )))
    }

    async fn dql_query(
        &self,
        dql: &str,
        vars: HashMap<String, String>,
    ) -> Result<serde_json::Value, CoreError> {
        let mut grpc = Grpc::new(self.channel.clone());
        grpc.ready()
            .await
            .map_err(|e| CoreError::Driver(format!("dgraph grpc ready error: {e}")))?;
        let path = tonic::codegen::http::uri::PathAndQuery::from_static("/api.Dgraph/Query");
        let codec: ProstCodec<Request, Response> = ProstCodec::default();
        let req = Request {
            query: dql.to_string(),
            vars,
            read_only: true,
            ..Default::default()
        };
        let resp = grpc
            .unary(tonic::Request::new(req), path, codec)
            .await
            .map_err(|e| CoreError::Driver(format!("dgraph query error: {e}")))?;
        let json_bytes = resp.into_inner().json;
        if json_bytes.is_empty() {
            return Ok(serde_json::json!({}));
        }
        Ok(serde_json::from_slice(&json_bytes)?)
    }

    async fn dql_upsert(
        &self,
        lookup_dql: &str,
        vars: HashMap<String, String>,
        cond: &str,
        set_obj: serde_json::Value,
    ) -> Result<(), CoreError> {
        let set_bytes = serde_json::to_vec(&set_obj)?;
        for attempt in 0..8 {
            let mut grpc = Grpc::new(self.channel.clone());
            grpc.ready()
                .await
                .map_err(|e| CoreError::Driver(format!("dgraph grpc ready error: {e}")))?;
            let path = tonic::codegen::http::uri::PathAndQuery::from_static("/api.Dgraph/Query");
            let codec: ProstCodec<Request, Response> = ProstCodec::default();
            let req = Request {
                query: lookup_dql.to_string(),
                vars: vars.clone(),
                mutations: vec![Mutation {
                    set_json: set_bytes.clone(),
                    cond: cond.to_string(),
                    commit_now: true,
                    ..Default::default()
                }],
                commit_now: true,
                ..Default::default()
            };
            match grpc.unary(tonic::Request::new(req), path, codec).await {
                Ok(_) => return Ok(()),
                Err(e) => {
                    let msg = e.to_string();
                    if (msg.contains("Transaction has been aborted")
                        || msg.contains("Aborted")
                        || msg.contains("Please retry"))
                        && attempt < 7
                    {
                        tokio::time::sleep(std::time::Duration::from_millis(50 * (attempt + 1)))
                            .await;
                        continue;
                    }
                    return Err(CoreError::Driver(format!("dgraph upsert error: {e}")));
                }
            }
        }
        unreachable!("dql_upsert loop always returns")
    }

    fn all_tg_del_nquads() -> Vec<u8> {
        const PREDICATES: &[&str] = &[
            "tg_kind",
            "tg_group_id",
            "tg_uuid",
            "tg_name",
            "tg_name_lower",
            "tg_source",
            "tg_source_description",
            "tg_content",
            "tg_labels",
            "tg_summary",
            "tg_attributes",
            "tg_edge_name",
            "tg_fact",
            "tg_episodes",
            "tg_entity_edges",
            "tg_source_uuid",
            "tg_target_uuid",
            "tg_valid_at",
            "tg_invalid_at",
            "tg_created_at",
            "tg_expired_at",
            "tg_embedding_json",
        ];
        PREDICATES
            .iter()
            .map(|p| format!("<uid(u)> <{p}> * .\n"))
            .collect::<String>()
            .into_bytes()
    }

    async fn dql_delete_with_retry(
        &self,
        lookup: &str,
        vars: HashMap<String, String>,
        del_nquads: Vec<u8>,
    ) -> Result<(), CoreError> {
        for attempt in 0..8 {
            let mut grpc = Grpc::new(self.channel.clone());
            grpc.ready()
                .await
                .map_err(|e| CoreError::Driver(format!("dgraph grpc ready error: {e}")))?;
            let path = tonic::codegen::http::uri::PathAndQuery::from_static("/api.Dgraph/Query");
            let codec: ProstCodec<Request, Response> = ProstCodec::default();
            let req = Request {
                query: lookup.to_string(),
                vars: vars.clone(),
                mutations: vec![Mutation {
                    del_nquads: del_nquads.clone(),
                    commit_now: true,
                    ..Default::default()
                }],
                commit_now: true,
                ..Default::default()
            };
            match grpc.unary(tonic::Request::new(req), path, codec).await {
                Ok(_) => return Ok(()),
                Err(e) => {
                    let msg = e.to_string();
                    if (msg.contains("Transaction has been aborted")
                        || msg.contains("Aborted")
                        || msg.contains("Please retry"))
                        && attempt < 7
                    {
                        tokio::time::sleep(std::time::Duration::from_millis(50 * (attempt + 1)))
                            .await;
                        continue;
                    }
                    return Err(CoreError::Driver(format!("dgraph delete error: {e}")));
                }
            }
        }
        unreachable!("dql_delete_with_retry loop always returns")
    }

    /// Deletes all Dgraph nodes belonging to `group_id` via a DQL delete mutation
    /// (intended for deterministic test cleanup).
    pub async fn cleanup_group(&self, group_id: &str) -> Result<(), CoreError> {
        let lookup = r#"query q($group_id: string) {
            items(func: eq(tg_group_id, $group_id)) {
                u as uid
            }
        }"#;
        let vars = HashMap::from([("$group_id".to_string(), group_id.to_string())]);
        self.dql_delete_with_retry(lookup, vars, Self::all_tg_del_nquads())
            .await
    }
}

fn parse_uuid(s: &str) -> Result<Uuid, CoreError> {
    Uuid::parse_str(s).map_err(|e| CoreError::Driver(format!("invalid uuid '{s}': {e}")))
}

fn parse_dt(s: &str) -> Result<DateTime<Utc>, CoreError> {
    DateTime::parse_from_rfc3339(s)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| CoreError::Driver(format!("invalid rfc3339 timestamp '{s}': {e}")))
}

fn parse_opt_dt(v: &serde_json::Value) -> Result<Option<DateTime<Utc>>, CoreError> {
    match v.as_str() {
        Some(s) if !s.is_empty() => Ok(Some(parse_dt(s)?)),
        _ => Ok(None),
    }
}

fn source_to_str(src: EpisodeSource) -> &'static str {
    match src {
        EpisodeSource::Text => "text",
        EpisodeSource::Message => "message",
        EpisodeSource::Json => "json",
    }
}

fn str_to_source(s: &str) -> EpisodeSource {
    match s {
        "message" => EpisodeSource::Message,
        "json" => EpisodeSource::Json,
        _ => EpisodeSource::Text,
    }
}

fn json_to_episode(v: &serde_json::Value) -> Result<EpisodicNode, CoreError> {
    let edge_strs: Vec<String> =
        serde_json::from_value(v["tg_entity_edges"].clone()).unwrap_or_default();
    let mut entity_edges = Vec::with_capacity(edge_strs.len());
    for s in edge_strs {
        entity_edges.push(parse_uuid(&s)?);
    }

    Ok(EpisodicNode {
        uuid: parse_uuid(v["tg_uuid"].as_str().unwrap_or_default())?,
        group_id: v["tg_group_id"].as_str().unwrap_or_default().to_string(),
        name: v["tg_name"].as_str().unwrap_or_default().to_string(),
        source: str_to_source(v["tg_source"].as_str().unwrap_or("text")),
        source_description: v["tg_source_description"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
        content: v["tg_content"].as_str().unwrap_or_default().to_string(),
        valid_at: parse_dt(v["tg_valid_at"].as_str().unwrap_or_default())?,
        invalid_at: parse_opt_dt(&v["tg_invalid_at"])?,
        created_at: parse_dt(v["tg_created_at"].as_str().unwrap_or_default())?,
        expired_at: parse_opt_dt(&v["tg_expired_at"])?,
        entity_edges,
    })
}

fn json_to_entity(v: &serde_json::Value) -> Result<EntityNode, CoreError> {
    let attrs_str = v["tg_attributes"].as_str().unwrap_or("{}");
    let attributes: serde_json::Value = serde_json::from_str(attrs_str)?;
    let name_embedding: Option<Vec<f32>> = v["tg_embedding_json"]
        .as_str()
        .and_then(|s| serde_json::from_str(s).ok());

    Ok(EntityNode {
        uuid: parse_uuid(v["tg_uuid"].as_str().unwrap_or_default())?,
        group_id: v["tg_group_id"].as_str().unwrap_or_default().to_string(),
        name: v["tg_name"].as_str().unwrap_or_default().to_string(),
        labels: serde_json::from_value(v["tg_labels"].clone()).unwrap_or_default(),
        summary: v["tg_summary"].as_str().unwrap_or_default().to_string(),
        attributes,
        name_embedding,
        valid_at: parse_dt(v["tg_valid_at"].as_str().unwrap_or_default())?,
        invalid_at: parse_opt_dt(&v["tg_invalid_at"])?,
        created_at: parse_dt(v["tg_created_at"].as_str().unwrap_or_default())?,
        expired_at: parse_opt_dt(&v["tg_expired_at"])?,
    })
}

fn json_to_entity_edge(v: &serde_json::Value) -> Result<EntityEdge, CoreError> {
    let attrs_str = v["tg_attributes"].as_str().unwrap_or("{}");
    let attributes: serde_json::Value = serde_json::from_str(attrs_str)?;
    let fact_embedding: Option<Vec<f32>> = v["tg_embedding_json"]
        .as_str()
        .and_then(|s| serde_json::from_str(s).ok());
    let ep_strs: Vec<String> = serde_json::from_value(v["tg_episodes"].clone()).unwrap_or_default();
    let mut episodes = Vec::with_capacity(ep_strs.len());
    for s in ep_strs {
        episodes.push(parse_uuid(&s)?);
    }

    Ok(EntityEdge {
        uuid: parse_uuid(v["tg_uuid"].as_str().unwrap_or_default())?,
        group_id: v["tg_group_id"].as_str().unwrap_or_default().to_string(),
        source_node_uuid: parse_uuid(v["tg_source_uuid"].as_str().unwrap_or_default())?,
        target_node_uuid: parse_uuid(v["tg_target_uuid"].as_str().unwrap_or_default())?,
        name: v["tg_edge_name"].as_str().unwrap_or_default().to_string(),
        fact: v["tg_fact"].as_str().unwrap_or_default().to_string(),
        fact_embedding,
        episodes,
        attributes,
        valid_at: parse_dt(v["tg_valid_at"].as_str().unwrap_or_default())?,
        invalid_at: parse_opt_dt(&v["tg_invalid_at"])?,
        created_at: parse_dt(v["tg_created_at"].as_str().unwrap_or_default())?,
        expired_at: parse_opt_dt(&v["tg_expired_at"])?,
    })
}

#[async_trait]
impl GraphDriver for DgraphDriver {
    fn capabilities(&self) -> DriverCapabilities {
        DriverCapabilities {
            driver_name: "dgraph".to_string(),
            supports_vector_search: false,
            supports_fulltext_search: true,
            supports_graph_traversal: true,
            supports_transactions: true,
            supports_batch_writes: true,
            max_embedding_dims: None,
        }
    }

    async fn health_check(&self) -> Result<(), CoreError> {
        let mut grpc = Grpc::new(self.channel.clone());
        grpc.ready()
            .await
            .map_err(|e| CoreError::Driver(format!("dgraph grpc ready error: {e}")))?;
        let path = tonic::codegen::http::uri::PathAndQuery::from_static("/api.Dgraph/CheckVersion");
        let codec: ProstCodec<Check, Version> = ProstCodec::default();
        grpc.unary(tonic::Request::new(Check {}), path, codec)
            .await
            .map_err(|e| CoreError::Driver(format!("dgraph health check error: {e}")))?;
        Ok(())
    }

    async fn save_episode(&self, episode: &EpisodicNode) -> Result<(), CoreError> {
        let lookup = r#"query q($group_id: string, $uuid: string) {
            existing(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "episode")) {
                u as uid
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), episode.group_id.clone()),
            ("$uuid".to_string(), episode.uuid.to_string()),
        ]);
        let obj = serde_json::json!({
            "uid": "uid(u)",
            "tg_kind": "episode",
            "tg_group_id": episode.group_id,
            "tg_uuid": episode.uuid.to_string(),
            "tg_name": episode.name,
            "tg_source": source_to_str(episode.source),
            "tg_source_description": episode.source_description,
            "tg_content": episode.content,
            "tg_valid_at": episode.valid_at.to_rfc3339(),
            "tg_invalid_at": episode.invalid_at.map(|d| d.to_rfc3339()),
            "tg_created_at": episode.created_at.to_rfc3339(),
            "tg_expired_at": episode.expired_at.map(|d| d.to_rfc3339()),
            "tg_entity_edges": episode.entity_edges.iter().map(Uuid::to_string).collect::<Vec<_>>(),
        });
        self.dql_upsert(lookup, vars, "", obj).await
    }

    async fn get_episode(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EpisodicNode>, CoreError> {
        let dql = r#"query q($group_id: string, $uuid: string) {
            items(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "episode")) {
                tg_group_id tg_uuid tg_name tg_source tg_source_description tg_content
                tg_valid_at tg_invalid_at tg_created_at tg_expired_at tg_entity_edges
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), group_id.to_string()),
            ("$uuid".to_string(), uuid.to_string()),
        ]);
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(None);
        };
        match arr.first() {
            Some(v) => Ok(Some(json_to_episode(v)?)),
            None => Ok(None),
        }
    }

    async fn list_episodes(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EpisodicNode>, CoreError> {
        let dql = r#"query q($group_id: string) {
            items(func: eq(tg_group_id, $group_id)) @filter(eq(tg_kind, "episode")) {
                tg_group_id tg_uuid tg_name tg_source tg_source_description tg_content
                tg_valid_at tg_invalid_at tg_created_at tg_expired_at tg_entity_edges
            }
        }"#;
        let vars = HashMap::from([("$group_id".to_string(), group_id.to_string())]);
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(Vec::new());
        };
        let mut episodes: Vec<EpisodicNode> = arr
            .iter()
            .map(json_to_episode)
            .collect::<Result<Vec<_>, _>>()?;
        episodes.sort_by(|a, b| {
            b.valid_at
                .cmp(&a.valid_at)
                .then_with(|| a.uuid.cmp(&b.uuid))
        });
        episodes.truncate(limit);
        Ok(episodes)
    }

    async fn save_entity(&self, entity: &EntityNode) -> Result<(), CoreError> {
        let lookup = r#"query q($group_id: string, $uuid: string) {
            existing(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "entity")) {
                u as uid
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), entity.group_id.clone()),
            ("$uuid".to_string(), entity.uuid.to_string()),
        ]);
        let emb_json = entity
            .name_embedding
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        let obj = serde_json::json!({
            "uid": "uid(u)",
            "tg_kind": "entity",
            "tg_group_id": entity.group_id,
            "tg_uuid": entity.uuid.to_string(),
            "tg_name": entity.name,
            "tg_name_lower": entity.name.to_lowercase(),
            "tg_labels": entity.labels,
            "tg_summary": entity.summary,
            "tg_attributes": serde_json::to_string(&entity.attributes)?,
            "tg_embedding_json": emb_json,
            "tg_valid_at": entity.valid_at.to_rfc3339(),
            "tg_invalid_at": entity.invalid_at.map(|d| d.to_rfc3339()),
            "tg_created_at": entity.created_at.to_rfc3339(),
            "tg_expired_at": entity.expired_at.map(|d| d.to_rfc3339()),
        });
        self.dql_upsert(lookup, vars, "", obj).await
    }

    async fn get_entity(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityNode>, CoreError> {
        let dql = r#"query q($group_id: string, $uuid: string) {
            items(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "entity")) {
                tg_group_id tg_uuid tg_name tg_labels tg_summary tg_attributes
                tg_embedding_json tg_valid_at tg_invalid_at tg_created_at tg_expired_at
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), group_id.to_string()),
            ("$uuid".to_string(), uuid.to_string()),
        ]);
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(None);
        };
        match arr.first() {
            Some(v) => Ok(Some(json_to_entity(v)?)),
            None => Ok(None),
        }
    }

    async fn find_entity_by_name(
        &self,
        group_id: &str,
        name: &str,
    ) -> Result<Option<EntityNode>, CoreError> {
        let dql = r#"query q($group_id: string, $name_lower: string) {
            items(func: eq(tg_name_lower, $name_lower), first: 1) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "entity")) {
                tg_group_id tg_uuid tg_name tg_labels tg_summary tg_attributes
                tg_embedding_json tg_valid_at tg_invalid_at tg_created_at tg_expired_at
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), group_id.to_string()),
            ("$name_lower".to_string(), name.to_lowercase()),
        ]);
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(None);
        };
        match arr.first() {
            Some(v) => Ok(Some(json_to_entity(v)?)),
            None => Ok(None),
        }
    }

    async fn save_episodic_edge(&self, edge: &EpisodicEdge) -> Result<(), CoreError> {
        let lookup = r#"query q($group_id: string, $uuid: string) {
            existing(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "episodic_edge")) {
                u as uid
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), edge.group_id.clone()),
            ("$uuid".to_string(), edge.uuid.to_string()),
        ]);
        let obj = serde_json::json!({
            "uid": "uid(u)",
            "tg_kind": "episodic_edge",
            "tg_group_id": edge.group_id,
            "tg_uuid": edge.uuid.to_string(),
            "tg_source_uuid": edge.source_node_uuid.to_string(),
            "tg_target_uuid": edge.target_node_uuid.to_string(),
            "tg_valid_at": edge.valid_at.to_rfc3339(),
            "tg_invalid_at": edge.invalid_at.map(|d| d.to_rfc3339()),
            "tg_created_at": edge.created_at.to_rfc3339(),
            "tg_expired_at": edge.expired_at.map(|d| d.to_rfc3339()),
        });
        self.dql_upsert(lookup, vars, "", obj).await
    }

    async fn save_entity_edge(&self, edge: &EntityEdge) -> Result<(), CoreError> {
        let lookup = r#"query q($group_id: string, $uuid: string) {
            existing(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "entity_edge")) {
                u as uid
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), edge.group_id.clone()),
            ("$uuid".to_string(), edge.uuid.to_string()),
        ]);
        let emb_json = edge
            .fact_embedding
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        let obj = serde_json::json!({
            "uid": "uid(u)",
            "tg_kind": "entity_edge",
            "tg_group_id": edge.group_id,
            "tg_uuid": edge.uuid.to_string(),
            "tg_source_uuid": edge.source_node_uuid.to_string(),
            "tg_target_uuid": edge.target_node_uuid.to_string(),
            "tg_edge_name": edge.name,
            "tg_fact": edge.fact,
            "tg_embedding_json": emb_json,
            "tg_episodes": edge.episodes.iter().map(Uuid::to_string).collect::<Vec<_>>(),
            "tg_attributes": serde_json::to_string(&edge.attributes)?,
            "tg_valid_at": edge.valid_at.to_rfc3339(),
            "tg_invalid_at": edge.invalid_at.map(|d| d.to_rfc3339()),
            "tg_created_at": edge.created_at.to_rfc3339(),
            "tg_expired_at": edge.expired_at.map(|d| d.to_rfc3339()),
        });
        self.dql_upsert(lookup, vars, "", obj).await
    }

    async fn get_entity_edge(
        &self,
        group_id: &str,
        uuid: Uuid,
    ) -> Result<Option<EntityEdge>, CoreError> {
        let dql = r#"query q($group_id: string, $uuid: string) {
            items(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "entity_edge")) {
                tg_group_id tg_uuid tg_source_uuid tg_target_uuid tg_edge_name tg_fact
                tg_embedding_json tg_episodes tg_attributes
                tg_valid_at tg_invalid_at tg_created_at tg_expired_at
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), group_id.to_string()),
            ("$uuid".to_string(), uuid.to_string()),
        ]);
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(None);
        };
        match arr.first() {
            Some(v) => Ok(Some(json_to_entity_edge(v)?)),
            None => Ok(None),
        }
    }

    async fn get_entity_edges(
        &self,
        group_id: &str,
        node_uuid: Uuid,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let dql = r#"query q($group_id: string, $node_uuid: string) {
            items(func: eq(tg_group_id, $group_id), orderdesc: tg_valid_at)
                @filter(eq(tg_kind, "entity_edge") AND (eq(tg_source_uuid, $node_uuid) OR eq(tg_target_uuid, $node_uuid))) {
                tg_group_id tg_uuid tg_source_uuid tg_target_uuid tg_edge_name tg_fact
                tg_embedding_json tg_episodes tg_attributes
                tg_valid_at tg_invalid_at tg_created_at tg_expired_at
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), group_id.to_string()),
            ("$node_uuid".to_string(), node_uuid.to_string()),
        ]);
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(Vec::new());
        };
        arr.iter().map(json_to_entity_edge).collect()
    }

    async fn find_edges_between(
        &self,
        group_id: &str,
        source_uuid: Uuid,
        target_uuid: Uuid,
        name: Option<&str>,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let dql = if name.is_some() {
            r#"query q($group_id: string, $src: string, $dst: string, $name: string) {
                items(func: eq(tg_group_id, $group_id), orderasc: tg_valid_at)
                    @filter(eq(tg_kind, "entity_edge") AND eq(tg_source_uuid, $src) AND eq(tg_target_uuid, $dst) AND eq(tg_edge_name, $name)) {
                    tg_group_id tg_uuid tg_source_uuid tg_target_uuid tg_edge_name tg_fact
                    tg_embedding_json tg_episodes tg_attributes
                    tg_valid_at tg_invalid_at tg_created_at tg_expired_at
                }
            }"#
        } else {
            r#"query q($group_id: string, $src: string, $dst: string) {
                items(func: eq(tg_group_id, $group_id), orderasc: tg_valid_at)
                    @filter(eq(tg_kind, "entity_edge") AND eq(tg_source_uuid, $src) AND eq(tg_target_uuid, $dst)) {
                    tg_group_id tg_uuid tg_source_uuid tg_target_uuid tg_edge_name tg_fact
                    tg_embedding_json tg_episodes tg_attributes
                    tg_valid_at tg_invalid_at tg_created_at tg_expired_at
                }
            }"#
        };
        let mut vars = HashMap::from([
            ("$group_id".to_string(), group_id.to_string()),
            ("$src".to_string(), source_uuid.to_string()),
            ("$dst".to_string(), target_uuid.to_string()),
        ]);
        if let Some(n) = name {
            vars.insert("$name".to_string(), n.to_string());
        }
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(Vec::new());
        };
        arr.iter().map(json_to_entity_edge).collect()
    }

    async fn invalidate_edge(
        &self,
        group_id: &str,
        edge_uuid: Uuid,
        invalid_at: DateTime<Utc>,
        expired_at: DateTime<Utc>,
    ) -> Result<(), CoreError> {
        let mut edge = self
            .get_entity_edge(group_id, edge_uuid)
            .await?
            .ok_or_else(|| CoreError::NotFound {
                kind: "entity_edge",
                group_id: group_id.to_string(),
                uuid: edge_uuid,
            })?;
        edge.invalid_at = Some(invalid_at);
        edge.expired_at = Some(expired_at);
        self.save_entity_edge(&edge).await
    }

    async fn search_edges_text(
        &self,
        group_id: &str,
        query_text: &str,
        limit: usize,
    ) -> Result<Vec<EntityEdge>, CoreError> {
        let (dql, vars) = if query_text.trim().is_empty() {
            (
                r#"query q($group_id: string, $limit: int) {
                    items(func: eq(tg_group_id, $group_id), orderdesc: tg_valid_at, first: $limit)
                        @filter(eq(tg_kind, "entity_edge")) {
                        tg_group_id tg_uuid tg_source_uuid tg_target_uuid tg_edge_name tg_fact
                        tg_embedding_json tg_episodes tg_attributes
                        tg_valid_at tg_invalid_at tg_created_at tg_expired_at
                    }
                }"#,
                HashMap::from([
                    ("$group_id".to_string(), group_id.to_string()),
                    ("$limit".to_string(), limit.to_string()),
                ]),
            )
        } else {
            (
                r#"query q($group_id: string, $q: string, $limit: int) {
                    items(func: anyoftext(tg_fact, $q), first: $limit)
                        @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "entity_edge")) {
                        tg_group_id tg_uuid tg_source_uuid tg_target_uuid tg_edge_name tg_fact
                        tg_embedding_json tg_episodes tg_attributes
                        tg_valid_at tg_invalid_at tg_created_at tg_expired_at
                    }
                }"#,
                HashMap::from([
                    ("$group_id".to_string(), group_id.to_string()),
                    ("$q".to_string(), query_text.to_string()),
                    ("$limit".to_string(), limit.to_string()),
                ]),
            )
        };
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(Vec::new());
        };
        arr.iter().map(json_to_entity_edge).collect()
    }

    async fn search_edges_vector(
        &self,
        _group_id: &str,
        _embedding: &[f32],
        _limit: usize,
    ) -> Result<Vec<(EntityEdge, f32)>, CoreError> {
        Ok(Vec::new())
    }

    async fn get_subgraph(
        &self,
        group_id: &str,
        center_uuid: Uuid,
        max_hops: usize,
        as_of: Option<DateTime<Utc>>,
    ) -> Result<Subgraph, CoreError> {
        if max_hops == 0 {
            let nodes = self
                .get_entity(group_id, center_uuid)
                .await?
                .into_iter()
                .collect();
            return Ok(Subgraph {
                group_id: group_id.to_string(),
                nodes,
                edges: Vec::new(),
                episodes: Vec::new(),
            });
        }
        let mut visited = BTreeSet::new();
        let mut frontier = vec![center_uuid];
        visited.insert(center_uuid);
        let mut edges_map: HashMap<Uuid, EntityEdge> = HashMap::new();

        for _ in 0..max_hops.clamp(1, 8) {
            let mut next_frontier = Vec::new();
            for node_id in frontier {
                for edge in self.get_entity_edges(group_id, node_id).await? {
                    if !edge.matches_temporal(as_of, None, false) {
                        continue;
                    }
                    let neighbor = if edge.source_node_uuid == node_id {
                        edge.target_node_uuid
                    } else {
                        edge.source_node_uuid
                    };
                    edges_map.insert(edge.uuid, edge);
                    if visited.insert(neighbor) {
                        next_frontier.push(neighbor);
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }

        let mut nodes = Vec::new();
        for id in visited {
            if let Some(node) = self.get_entity(group_id, id).await? {
                nodes.push(node);
            }
        }
        nodes.sort_by_key(|n| n.uuid);

        Ok(Subgraph {
            group_id: group_id.to_string(),
            nodes,
            edges: edges_map.into_values().collect(),
            episodes: Vec::new(),
        })
    }

    async fn list_entities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<EntityNode>, CoreError> {
        let dql = r#"query q($group_id: string) {
            items(func: eq(tg_group_id, $group_id)) @filter(eq(tg_kind, "entity")) {
                tg_group_id tg_uuid tg_name tg_labels tg_summary tg_attributes
                tg_valid_at tg_invalid_at tg_created_at tg_expired_at tg_embedding_json
            }
        }"#;
        let vars = HashMap::from([("$group_id".to_string(), group_id.to_string())]);
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(Vec::new());
        };
        let mut nodes: Vec<EntityNode> = arr
            .iter()
            .map(json_to_entity)
            .collect::<Result<Vec<_>, _>>()?;
        nodes.sort_by_key(|n| n.uuid);
        nodes.truncate(limit);
        Ok(nodes)
    }

    async fn delete_episode(&self, group_id: &str, uuid: Uuid) -> Result<bool, CoreError> {
        let dql = r#"query q($group_id: string, $uuid: string) {
            items(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "episode")) {
                uid
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), group_id.to_string()),
            ("$uuid".to_string(), uuid.to_string()),
        ]);
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(false);
        };
        if arr.is_empty() {
            return Ok(false);
        }
        let lookup = r#"query q($group_id: string, $uuid: string) {
            items(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "episode")) {
                u as uid
            }
        }"#;
        let del_nquads = Self::all_tg_del_nquads();
        let vars2 = HashMap::from([
            ("$group_id".to_string(), group_id.to_string()),
            ("$uuid".to_string(), uuid.to_string()),
        ]);
        self.dql_delete_with_retry(lookup, vars2, del_nquads)
            .await?;
        Ok(true)
    }

    async fn delete_entity_edges_by_type(
        &self,
        group_id: &str,
        edge_name: &str,
    ) -> Result<usize, CoreError> {
        let dql = r#"query q($group_id: string, $edge_name: string) {
            items(func: eq(tg_group_id, $group_id)) @filter(eq(tg_kind, "entity_edge") AND eq(tg_edge_name, $edge_name)) {
                uid
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), group_id.to_string()),
            ("$edge_name".to_string(), edge_name.to_string()),
        ]);
        let res = self.dql_query(dql, vars.clone()).await?;
        let count = res["items"].as_array().map_or(0, Vec::len);
        if count == 0 {
            return Ok(0);
        }
        let lookup = r#"query q($group_id: string, $edge_name: string) {
            items(func: eq(tg_group_id, $group_id)) @filter(eq(tg_kind, "entity_edge") AND eq(tg_edge_name, $edge_name)) {
                u as uid
            }
        }"#;
        self.dql_delete_with_retry(lookup, vars, Self::all_tg_del_nquads())
            .await?;
        Ok(count)
    }

    async fn delete_group(&self, group_id: &str) -> Result<(), CoreError> {
        self.cleanup_group(group_id).await
    }

    async fn save_community(&self, community: &CommunityNode) -> Result<(), CoreError> {
        let lookup = r#"query q($group_id: string, $uuid: string) {
            existing(func: eq(tg_uuid, $uuid)) @filter(eq(tg_group_id, $group_id) AND eq(tg_kind, "community")) {
                u as uid
            }
        }"#;
        let vars = HashMap::from([
            ("$group_id".to_string(), community.group_id.clone()),
            ("$uuid".to_string(), community.uuid.to_string()),
        ]);
        let obj = serde_json::json!({
            "uid": "uid(u)",
            "tg_kind": "community",
            "tg_group_id": community.group_id,
            "tg_uuid": community.uuid.to_string(),
            "tg_name": community.name,
            "tg_summary": community.summary,
            "tg_entity_edges": community.member_entity_uuids.iter().map(Uuid::to_string).collect::<Vec<_>>(),
            "tg_created_at": community.created_at.to_rfc3339(),
        });
        self.dql_upsert(lookup, vars, "", obj).await
    }

    async fn list_communities(
        &self,
        group_id: &str,
        limit: usize,
    ) -> Result<Vec<CommunityNode>, CoreError> {
        let dql = r#"query q($group_id: string) {
            items(func: eq(tg_group_id, $group_id)) @filter(eq(tg_kind, "community")) {
                tg_group_id tg_uuid tg_name tg_summary tg_entity_edges tg_created_at
            }
        }"#;
        let vars = HashMap::from([("$group_id".to_string(), group_id.to_string())]);
        let res = self.dql_query(dql, vars).await?;
        let Some(arr) = res["items"].as_array() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            let member_entity_uuids = v["tg_entity_edges"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str())
                        .map(parse_uuid)
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()?
                .unwrap_or_default();
            out.push(CommunityNode {
                uuid: parse_uuid(v["tg_uuid"].as_str().unwrap_or_default())?,
                group_id: v["tg_group_id"].as_str().unwrap_or_default().to_string(),
                name: v["tg_name"].as_str().unwrap_or_default().to_string(),
                summary: v["tg_summary"].as_str().unwrap_or_default().to_string(),
                member_entity_uuids,
                created_at: parse_dt(v["tg_created_at"].as_str().unwrap_or_default())?,
            });
        }
        out.sort_by(|a, b| {
            b.created_at
                .cmp(&a.created_at)
                .then_with(|| a.uuid.cmp(&b.uuid))
        });
        out.truncate(limit);
        Ok(out)
    }
}

/// Builds a DQL `OR` temporal filter with unique, indexed parameter names per branch
/// so later branches never overwrite earlier parameter bindings.
pub fn build_disjoint_temporal_or_dql(
    windows: &[(DateTime<Utc>, DateTime<Utc>)],
) -> (String, HashMap<String, String>) {
    if windows.is_empty() {
        return (String::new(), HashMap::new());
    }
    let mut clauses = Vec::with_capacity(windows.len());
    let mut vars = HashMap::with_capacity(windows.len() * 2);
    for (idx, (start, end)) in windows.iter().enumerate() {
        let s_key = format!("$win_start_{idx}");
        let e_key = format!("$win_end_{idx}");
        clauses.push(format!(
            "(le(tg_valid_at, {s_key}) AND (NOT has(tg_invalid_at) OR lt({e_key}, tg_invalid_at)))"
        ));
        vars.insert(s_key, start.to_rfc3339());
        vars.insert(e_key, end.to_rfc3339());
    }
    (format!("({})", clauses.join(" OR ")), vars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dgraph_schema_has_no_cypher_and_config_roundtrips() {
        assert!(!DGRAPH_SCHEMA.contains("MATCH"));
        assert!(DGRAPH_SCHEMA.contains("tg_group_id: string @index(exact)"));
        assert!(DGRAPH_SCHEMA.contains("tg_fact: string @index(fulltext)"));
        let cfg = DgraphConfig::default();
        let json = serde_json::to_string(&cfg).unwrap();
        let parsed: DgraphConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, cfg);
    }

    #[test]
    fn disjoint_temporal_or_dql_uses_unique_var_names() {
        use chrono::TimeZone;
        let w0 = (
            Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap(),
            Utc.with_ymd_and_hms(2024, 2, 1, 0, 0, 0).unwrap(),
        );
        let w1 = (
            Utc.with_ymd_and_hms(2024, 6, 1, 0, 0, 0).unwrap(),
            Utc.with_ymd_and_hms(2024, 7, 1, 0, 0, 0).unwrap(),
        );
        let (filter, vars) = build_disjoint_temporal_or_dql(&[w0, w1]);
        assert!(filter.contains("$win_start_0"));
        assert!(filter.contains("$win_start_1"));
        assert_eq!(vars.len(), 4);
    }
}
