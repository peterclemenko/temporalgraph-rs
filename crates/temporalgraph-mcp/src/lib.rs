//! MCP server exposing [`TemporalEngine`] tools and read-only resources via `rmcp`.
//!
//! - Tools: `memory_add_episode`, `memory_search`, `memory_entity_history`,
//!   `memory_invalidate_fact`, and `memory_neighbors`.
//! - Resources/Templates: `temporalgraph://{group_id}/episodes`,
//!   `temporalgraph://{group_id}/episodes/{episode_uuid}`, and
//!   `temporalgraph://{group_id}/entities/{entity_name}`.
//! - Transports: `stdio` (with `tracing` strictly on `stderr`) and feature-gated
//!   `streamable-http`.

use std::sync::Arc;

use chrono::{DateTime, Utc};
use rmcp::handler::server::router::tool::ToolRouter;
pub use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{
    CallToolResult, ContentBlock, Implementation, ListResourceTemplatesResult,
    PaginatedRequestParams, ReadResourceRequestParams, ReadResourceResponse, ReadResourceResult,
    ResourceContents, ResourceTemplate, ServerCapabilities, ServerConfig,
};
use rmcp::schemars;
use rmcp::service::{RequestContext, RoleServer};
use rmcp::{ErrorData as McpError, ServerHandler, ServiceExt, tool, tool_handler, tool_router};
use serde::Deserialize;
use temporalgraph_core::{
    CoreError, EpisodeInput, EpisodeSource, GraphDriver, LlmClient, SearchQuery, TemporalEngine,
};
use uuid::Uuid;

#[cfg(feature = "streamable-http")]
pub use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};

/// Initializes `tracing` strictly on `stderr` so `stdout` remains dedicated to MCP JSON-RPC.
pub fn init_stdio_tracing() {
    let _ = temporalgraph_core::telemetry::init_stdio_telemetry("temporalgraph-mcp");
}

/// Parameters for `memory_add_episode`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemoryAddEpisodeParams {
    /// Optional caller-supplied episode UUID for idempotency.
    pub uuid: Option<String>,
    /// Optional tenant identifier (defaults to `"default"`).
    pub tenant_id: Option<String>,
    /// Graph group / namespace identifier.
    pub group_id: String,
    /// Human-readable episode name.
    pub name: String,
    /// Source modality: `"text"`, `"message"`, or `"json"` (defaults to `"text"`).
    pub source: Option<String>,
    /// Free-form source description.
    pub source_description: Option<String>,
    /// Episode text/content to ingest.
    pub content: String,
    /// RFC 3339 reference timestamp (`valid_at`); defaults to current UTC time.
    pub reference_time: Option<String>,
}

/// Parameters for `memory_search`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemorySearchParams {
    /// Optional tenant identifier.
    pub tenant_id: Option<String>,
    /// Graph group / namespace identifier.
    pub group_id: String,
    /// Natural-language search query.
    pub query: String,
    /// Maximum number of facts to return (defaults to 10).
    pub limit: Option<usize>,
    /// Point-in-time RFC 3339 timestamp (`valid_at <= as_of < invalid_at`).
    pub as_of: Option<String>,
    /// Optional transaction-time RFC 3339 timestamp.
    pub tx_as_of: Option<String>,
    /// Optional center entity UUID for graph-local traversal boost.
    pub center_node_uuid: Option<String>,
    /// Optional relation-name filter.
    pub edge_names: Option<Vec<String>>,
    /// Include invalidated/expired facts when `true`.
    pub include_invalid: Option<bool>,
}

/// Parameters for `memory_entity_history`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemoryEntityHistoryParams {
    /// Graph group / namespace identifier.
    pub group_id: String,
    /// Entity UUID (provide either `entity_uuid` or `entity_name`).
    pub entity_uuid: Option<String>,
    /// Entity name (used if `entity_uuid` is omitted).
    pub entity_name: Option<String>,
    /// Optional RFC 3339 point-in-time filter.
    pub as_of: Option<String>,
}

/// Parameters for `memory_invalidate_fact`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemoryInvalidateFactParams {
    /// Optional tenant identifier.
    pub tenant_id: Option<String>,
    /// Graph group / namespace identifier.
    pub group_id: String,
    /// UUID of the `EntityEdge` to invalidate.
    pub edge_uuid: String,
    /// RFC 3339 invalidation timestamp; defaults to current UTC time.
    pub invalid_at: Option<String>,
}

/// Parameters for `memory_neighbors`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemoryNeighborsParams {
    /// Graph group / namespace identifier.
    pub group_id: String,
    /// Center entity UUID.
    pub center_node_uuid: String,
    /// Maximum traversal hops (defaults to 1).
    pub max_hops: Option<usize>,
    /// Optional RFC 3339 point-in-time filter.
    pub as_of: Option<String>,
}

/// Parameters for `memory_search_nodes`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemorySearchNodesParams {
    pub group_id: String,
    pub query: String,
    pub labels: Option<Vec<String>>,
    pub limit: Option<usize>,
}

/// Parameters for `memory_search_episodes`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemorySearchEpisodesParams {
    pub group_id: String,
    pub query: String,
    pub limit: Option<usize>,
}

/// Parameters for `memory_build_communities`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemoryBuildCommunitiesParams {
    pub group_ids: Vec<String>,
}

/// Parameters for `memory_update_entity`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemoryUpdateEntityParams {
    pub group_id: String,
    pub entity_uuid: String,
    pub name: Option<String>,
    pub labels: Option<Vec<String>>,
    pub summary: Option<String>,
    pub attributes: Option<serde_json::Value>,
}

/// Parameters for `memory_update_edge`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemoryUpdateEdgeParams {
    pub group_id: String,
    pub edge_uuid: String,
    pub name: Option<String>,
    pub fact: Option<String>,
    pub attributes: Option<serde_json::Value>,
}

/// Parameters for `memory_delete_episode`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemoryDeleteEpisodeParams {
    pub group_id: String,
    pub episode_uuid: String,
}

/// Parameters for `memory_delete_group`.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct MemoryDeleteGroupParams {
    pub group_id: String,
}

/// MCP server wrapper around [`TemporalEngine`].
#[derive(Clone)]
pub struct TemporalGraphMcp<D: GraphDriver + 'static, L: LlmClient + 'static> {
    engine: Arc<TemporalEngine<D, L>>,
    #[allow(dead_code)]
    tool_router: ToolRouter<Self>,
}

fn tool_error_result(code: &str, message: impl Into<String>) -> CallToolResult {
    let payload = serde_json::json!({
        "error": {
            "code": code,
            "message": message.into(),
        }
    });
    CallToolResult::error(vec![ContentBlock::text(payload.to_string())])
}

fn tool_json_result<T: serde::Serialize>(value: &T) -> Result<CallToolResult, McpError> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| McpError::internal_error(format!("failed to serialize result: {e}"), None))?;
    Ok(CallToolResult::success(vec![ContentBlock::text(text)]))
}

fn map_core_err_to_tool_or_protocol(err: CoreError) -> Result<CallToolResult, McpError> {
    match err {
        CoreError::InvalidInput(msg) => Ok(tool_error_result("invalid_input", msg)),
        CoreError::NotFound {
            kind,
            group_id,
            uuid,
        } => Ok(tool_error_result(
            "not_found",
            format!("{kind} '{uuid}' was not found in group '{group_id}'"),
        )),
        CoreError::Driver(msg) => Err(McpError::internal_error(
            format!("graph driver error: {msg}"),
            None,
        )),
        CoreError::Llm(msg) => Err(McpError::internal_error(format!("llm error: {msg}"), None)),
        CoreError::Serialization(e) => Err(McpError::internal_error(
            format!("serialization error: {e}"),
            None,
        )),
    }
}

fn validate_group_id(group_id: &str) -> Result<(), CallToolResult> {
    if group_id.trim().is_empty() {
        Err(tool_error_result(
            "invalid_input",
            "group_id must not be empty",
        ))
    } else {
        Ok(())
    }
}

fn parse_uuid_arg(field: &str, raw: &str) -> Result<Uuid, CallToolResult> {
    Uuid::parse_str(raw.trim()).map_err(|e| {
        tool_error_result(
            "invalid_uuid",
            format!("field '{field}' must be a valid UUID: {e}"),
        )
    })
}

fn parse_dt_arg(field: &str, raw: &str) -> Result<DateTime<Utc>, CallToolResult> {
    DateTime::parse_from_rfc3339(raw.trim())
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| {
            tool_error_result(
                "invalid_timestamp",
                format!("field '{field}' must be an RFC 3339 timestamp: {e}"),
            )
        })
}

fn parse_source_arg(raw: Option<&str>) -> Result<EpisodeSource, CallToolResult> {
    match raw.map(str::trim).map(str::to_lowercase).as_deref() {
        None | Some("text") => Ok(EpisodeSource::Text),
        Some("message") => Ok(EpisodeSource::Message),
        Some("json") => Ok(EpisodeSource::Json),
        Some(other) => Err(tool_error_result(
            "invalid_source",
            format!("unsupported source '{other}'; expected 'text', 'message', or 'json'"),
        )),
    }
}

#[tool_router]
impl<D: GraphDriver + 'static, L: LlmClient + 'static> TemporalGraphMcp<D, L> {
    /// Creates a new [`TemporalGraphMcp`] server backed by `engine`.
    pub fn new(engine: Arc<TemporalEngine<D, L>>) -> Self {
        Self {
            engine,
            tool_router: Self::tool_router(),
        }
    }

    /// Returns a reference to the underlying [`TemporalEngine`].
    pub fn engine(&self) -> &Arc<TemporalEngine<D, L>> {
        &self.engine
    }

    #[tool(
        name = "memory_add_episode",
        description = "Ingest an episode into the bi-temporal knowledge graph with entity/fact extraction and contradiction handling."
    )]
    pub async fn memory_add_episode(
        &self,
        Parameters(params): Parameters<MemoryAddEpisodeParams>,
    ) -> Result<CallToolResult, McpError> {
        let uuid = match params.uuid.as_deref() {
            Some(raw) => match parse_uuid_arg("uuid", raw) {
                Ok(u) => Some(u),
                Err(res) => return Ok(res),
            },
            None => None,
        };
        let source = match parse_source_arg(params.source.as_deref()) {
            Ok(s) => s,
            Err(res) => return Ok(res),
        };
        let reference_time = match params.reference_time.as_deref() {
            Some(raw) => match parse_dt_arg("reference_time", raw) {
                Ok(dt) => dt,
                Err(res) => return Ok(res),
            },
            None => Utc::now(),
        };

        let input = EpisodeInput {
            uuid,
            tenant_id: params.tenant_id,
            group_id: params.group_id,
            name: params.name,
            source,
            source_description: params.source_description.unwrap_or_default(),
            content: params.content,
            reference_time,
        };

        match self.engine.ingest_episode(input).await {
            Ok(res) => {
                tracing::info!(
                    group_id = %res.group_id,
                    episode_uuid = %res.episode_uuid,
                    tool = "memory_add_episode",
                    "mcp tool completed"
                );
                tool_json_result(&res)
            }
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_search",
        description = "Search bi-temporal facts using Reciprocal Rank Fusion (RRF) with optional point-in-time `as_of` filtering."
    )]
    pub async fn memory_search(
        &self,
        Parameters(params): Parameters<MemorySearchParams>,
    ) -> Result<CallToolResult, McpError> {
        let as_of = match params.as_of.as_deref() {
            Some(raw) => match parse_dt_arg("as_of", raw) {
                Ok(dt) => Some(dt),
                Err(res) => return Ok(res),
            },
            None => None,
        };
        let tx_as_of = match params.tx_as_of.as_deref() {
            Some(raw) => match parse_dt_arg("tx_as_of", raw) {
                Ok(dt) => Some(dt),
                Err(res) => return Ok(res),
            },
            None => None,
        };
        let center_node_uuid = match params.center_node_uuid.as_deref() {
            Some(raw) => match parse_uuid_arg("center_node_uuid", raw) {
                Ok(u) => Some(u),
                Err(res) => return Ok(res),
            },
            None => None,
        };

        let mut query = SearchQuery::new(params.group_id, params.query);
        query.tenant_id = params.tenant_id;
        query.limit = params.limit.unwrap_or(10);
        query.as_of = as_of;
        query.tx_as_of = tx_as_of;
        query.center_node_uuid = center_node_uuid;
        query.edge_names = params.edge_names.unwrap_or_default();
        query.include_invalid = params.include_invalid.unwrap_or(false);

        match self.engine.search(query).await {
            Ok(facts) => tool_json_result(&facts),
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_entity_history",
        description = "Retrieve an entity and its chronological fact edge history (including invalidated facts unless `as_of` is specified)."
    )]
    pub async fn memory_entity_history(
        &self,
        Parameters(params): Parameters<MemoryEntityHistoryParams>,
    ) -> Result<CallToolResult, McpError> {
        if let Err(res) = validate_group_id(&params.group_id) {
            return Ok(res);
        }
        if params.group_id.trim().is_empty() {
            return Ok(tool_error_result(
                "invalid_input",
                "group_id must not be empty",
            ));
        }
        let as_of = match params.as_of.as_deref() {
            Some(raw) => match parse_dt_arg("as_of", raw) {
                Ok(dt) => Some(dt),
                Err(res) => return Ok(res),
            },
            None => None,
        };

        let entity = if let Some(uuid_raw) = params.entity_uuid.as_deref() {
            let uuid = match parse_uuid_arg("entity_uuid", uuid_raw) {
                Ok(u) => u,
                Err(res) => return Ok(res),
            };
            match self
                .engine
                .driver()
                .get_entity(&params.group_id, uuid)
                .await
            {
                Ok(Some(ent)) => ent,
                Ok(None) => {
                    return Ok(tool_error_result(
                        "not_found",
                        format!("entity '{uuid}' not found in group '{}'", params.group_id),
                    ));
                }
                Err(err) => return map_core_err_to_tool_or_protocol(err),
            }
        } else if let Some(name) = params.entity_name.as_deref() {
            match self
                .engine
                .driver()
                .find_entity_by_name(&params.group_id, name)
                .await
            {
                Ok(Some(ent)) => ent,
                Ok(None) => {
                    return Ok(tool_error_result(
                        "not_found",
                        format!("entity '{name}' not found in group '{}'", params.group_id),
                    ));
                }
                Err(err) => return map_core_err_to_tool_or_protocol(err),
            }
        } else {
            return Ok(tool_error_result(
                "invalid_input",
                "either 'entity_uuid' or 'entity_name' must be provided",
            ));
        };

        let mut edges = match self
            .engine
            .driver()
            .get_entity_edges(&params.group_id, entity.uuid)
            .await
        {
            Ok(e) => e,
            Err(err) => return map_core_err_to_tool_or_protocol(err),
        };

        if let Some(t) = as_of {
            edges.retain(|e| e.is_valid_at(t));
        }

        tool_json_result(&serde_json::json!({
            "entity": entity,
            "edges": edges,
        }))
    }

    #[tool(
        name = "memory_invalidate_fact",
        description = "Invalidate a fact edge at a domain timestamp without hard-deleting it from the graph."
    )]
    pub async fn memory_invalidate_fact(
        &self,
        Parameters(params): Parameters<MemoryInvalidateFactParams>,
    ) -> Result<CallToolResult, McpError> {
        if let Err(res) = validate_group_id(&params.group_id) {
            return Ok(res);
        }
        let edge_uuid = match parse_uuid_arg("edge_uuid", &params.edge_uuid) {
            Ok(u) => u,
            Err(res) => return Ok(res),
        };
        let invalid_at = match params.invalid_at.as_deref() {
            Some(raw) => match parse_dt_arg("invalid_at", raw) {
                Ok(dt) => dt,
                Err(res) => return Ok(res),
            },
            None => Utc::now(),
        };

        match self
            .engine
            .invalidate_edge(
                params.tenant_id.as_deref(),
                &params.group_id,
                edge_uuid,
                invalid_at,
            )
            .await
        {
            Ok(()) => tool_json_result(&serde_json::json!({
                "invalidated": true,
                "edge_uuid": edge_uuid,
                "group_id": params.group_id,
                "invalid_at": invalid_at,
            })),
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_neighbors",
        description = "Retrieve a localized k-hop subgraph around a center entity, optionally filtered at `as_of`."
    )]
    pub async fn memory_neighbors(
        &self,
        Parameters(params): Parameters<MemoryNeighborsParams>,
    ) -> Result<CallToolResult, McpError> {
        if let Err(res) = validate_group_id(&params.group_id) {
            return Ok(res);
        }
        let center_uuid = match parse_uuid_arg("center_node_uuid", &params.center_node_uuid) {
            Ok(u) => u,
            Err(res) => return Ok(res),
        };
        let as_of = match params.as_of.as_deref() {
            Some(raw) => match parse_dt_arg("as_of", raw) {
                Ok(dt) => Some(dt),
                Err(res) => return Ok(res),
            },
            None => None,
        };
        let max_hops = params.max_hops.unwrap_or(1);

        match self
            .engine
            .get_subgraph(&params.group_id, center_uuid, max_hops, as_of)
            .await
        {
            Ok(subgraph) => tool_json_result(&subgraph),
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_search_nodes",
        description = "Search entity nodes in `group_id` with optional ontology label filtering."
    )]
    pub async fn memory_search_nodes(
        &self,
        Parameters(params): Parameters<MemorySearchNodesParams>,
    ) -> Result<CallToolResult, McpError> {
        let labels = params.labels.unwrap_or_default();
        match self
            .engine
            .search_nodes(
                &params.group_id,
                &params.query,
                &labels,
                params.limit.unwrap_or(10),
            )
            .await
        {
            Ok(nodes) => tool_json_result(&nodes),
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_search_episodes",
        description = "Search episodic records in `group_id`."
    )]
    pub async fn memory_search_episodes(
        &self,
        Parameters(params): Parameters<MemorySearchEpisodesParams>,
    ) -> Result<CallToolResult, McpError> {
        match self
            .engine
            .search_episodes(&params.group_id, &params.query, params.limit.unwrap_or(10))
            .await
        {
            Ok(eps) => tool_json_result(&eps),
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_build_communities",
        description = "Explicitly build communities across `group_ids` using bounded label propagation."
    )]
    pub async fn memory_build_communities(
        &self,
        Parameters(params): Parameters<MemoryBuildCommunitiesParams>,
    ) -> Result<CallToolResult, McpError> {
        if params.group_ids.is_empty() || params.group_ids.iter().any(|g| g.trim().is_empty()) {
            return Ok(tool_error_result(
                "invalid_input",
                "group_ids must be non-empty and contain no blank group_id",
            ));
        }
        match self.engine.build_communities(&params.group_ids).await {
            Ok(res) => tool_json_result(&res),
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_update_entity",
        description = "Update an entity node by `group_id` and `entity_uuid`, regenerating embeddings if name changes."
    )]
    pub async fn memory_update_entity(
        &self,
        Parameters(params): Parameters<MemoryUpdateEntityParams>,
    ) -> Result<CallToolResult, McpError> {
        if let Err(res) = validate_group_id(&params.group_id) {
            return Ok(res);
        }
        let uuid = match parse_uuid_arg("entity_uuid", &params.entity_uuid) {
            Ok(u) => u,
            Err(res) => return Ok(res),
        };
        match self
            .engine
            .update_entity(
                &params.group_id,
                uuid,
                params.name,
                params.labels,
                params.summary,
                params.attributes,
            )
            .await
        {
            Ok(entity) => tool_json_result(&entity),
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_update_edge",
        description = "Update an entity edge by `group_id` and `edge_uuid`, regenerating embeddings if fact changes."
    )]
    pub async fn memory_update_edge(
        &self,
        Parameters(params): Parameters<MemoryUpdateEdgeParams>,
    ) -> Result<CallToolResult, McpError> {
        if let Err(res) = validate_group_id(&params.group_id) {
            return Ok(res);
        }
        let uuid = match parse_uuid_arg("edge_uuid", &params.edge_uuid) {
            Ok(u) => u,
            Err(res) => return Ok(res),
        };
        match self
            .engine
            .update_entity_edge(
                &params.group_id,
                uuid,
                params.name,
                params.fact,
                params.attributes,
            )
            .await
        {
            Ok(edge) => tool_json_result(&edge),
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_delete_episode",
        description = "Delete a single episode by `group_id` and `episode_uuid`."
    )]
    pub async fn memory_delete_episode(
        &self,
        Parameters(params): Parameters<MemoryDeleteEpisodeParams>,
    ) -> Result<CallToolResult, McpError> {
        if let Err(res) = validate_group_id(&params.group_id) {
            return Ok(res);
        }
        let uuid = match parse_uuid_arg("episode_uuid", &params.episode_uuid) {
            Ok(u) => u,
            Err(res) => return Ok(res),
        };
        match self.engine.delete_episode(&params.group_id, uuid).await {
            Ok(deleted) => {
                tool_json_result(&serde_json::json!({ "deleted": deleted, "episode_uuid": uuid }))
            }
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }

    #[tool(
        name = "memory_delete_group",
        description = "Purge all nodes, edges, and communities belonging to `group_id`."
    )]
    pub async fn memory_delete_group(
        &self,
        Parameters(params): Parameters<MemoryDeleteGroupParams>,
    ) -> Result<CallToolResult, McpError> {
        if let Err(res) = validate_group_id(&params.group_id) {
            return Ok(res);
        }
        match self.engine.delete_group(&params.group_id).await {
            Ok(()) => tool_json_result(
                &serde_json::json!({ "deleted": true, "group_id": params.group_id }),
            ),
            Err(err) => map_core_err_to_tool_or_protocol(err),
        }
    }
}

#[tool_handler]
impl<D: GraphDriver + 'static, L: LlmClient + 'static> ServerHandler for TemporalGraphMcp<D, L> {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .build(),
        )
        .with_server_info(Implementation::new(
            "temporalgraph-mcp",
            env!("CARGO_PKG_VERSION"),
        ))
        .with_instructions(
            "Bi-temporal knowledge graph MCP server. All tools and resources are scoped by `group_id`.",
        )
    }

    async fn list_resource_templates(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourceTemplatesResult, McpError> {
        let templates = vec![
            ResourceTemplate::new("temporalgraph://{group_id}/episodes", "Group Episodes")
                .with_description("Recent episodes ingested into `group_id`.")
                .with_mime_type("application/json"),
            ResourceTemplate::new(
                "temporalgraph://{group_id}/episodes/{episode_uuid}",
                "Episode Record",
            )
            .with_description("Single episode record scoped by `group_id` and `episode_uuid`.")
            .with_mime_type("application/json"),
            ResourceTemplate::new(
                "temporalgraph://{group_id}/entities/{entity_name}",
                "Entity Summary",
            )
            .with_description(
                "Entity summary and incident edges scoped by `group_id` and `entity_name`.",
            )
            .with_mime_type("application/json"),
        ];

        Ok(ListResourceTemplatesResult::with_all_items(templates))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        let uri = request.uri.as_str();
        let Some(rest) = uri.strip_prefix("temporalgraph://") else {
            return Err(McpError::resource_not_found(
                format!("unsupported resource URI scheme: {uri}"),
                None,
            ));
        };

        let parts: Vec<&str> = rest.split('/').collect();
        match parts.as_slice() {
            [group_id, "episodes"] if !group_id.is_empty() => {
                let eps = self
                    .engine
                    .list_episodes(group_id, 50)
                    .await
                    .map_err(|e| McpError::internal_error(e.to_string(), None))?;
                let json = serde_json::to_string_pretty(&eps)
                    .map_err(|e| McpError::internal_error(e.to_string(), None))?;
                Ok(ReadResourceResult::new(vec![ResourceContents::text(json, uri)]).into())
            }
            [group_id, "episodes", episode_uuid_str] if !group_id.is_empty() => {
                let uuid = Uuid::parse_str(episode_uuid_str).map_err(|e| {
                    McpError::invalid_params(format!("invalid episode UUID: {e}"), None)
                })?;
                let ep = self
                    .engine
                    .get_episode(group_id, uuid)
                    .await
                    .map_err(|e| McpError::internal_error(e.to_string(), None))?
                    .ok_or_else(|| {
                        McpError::resource_not_found(
                            format!("episode '{uuid}' not found in group '{group_id}'"),
                            None,
                        )
                    })?;
                let json = serde_json::to_string_pretty(&ep)
                    .map_err(|e| McpError::internal_error(e.to_string(), None))?;
                Ok(ReadResourceResult::new(vec![ResourceContents::text(json, uri)]).into())
            }
            [group_id, "entities", entity_name] if !group_id.is_empty() => {
                let entity = self
                    .engine
                    .driver()
                    .find_entity_by_name(group_id, entity_name)
                    .await
                    .map_err(|e| McpError::internal_error(e.to_string(), None))?
                    .ok_or_else(|| {
                        McpError::resource_not_found(
                            format!("entity '{entity_name}' not found in group '{group_id}'"),
                            None,
                        )
                    })?;
                let edges = self
                    .engine
                    .driver()
                    .get_entity_edges(group_id, entity.uuid)
                    .await
                    .map_err(|e| McpError::internal_error(e.to_string(), None))?;
                let json = serde_json::to_string_pretty(&serde_json::json!({
                    "entity": entity,
                    "edges": edges,
                }))
                .map_err(|e| McpError::internal_error(e.to_string(), None))?;
                Ok(ReadResourceResult::new(vec![ResourceContents::text(json, uri)]).into())
            }
            _ => Err(McpError::resource_not_found(
                format!("unknown resource URI: {uri}"),
                None,
            )),
        }
    }
}

/// Runs [`TemporalGraphMcp`] over `stdio` transport with `tracing` directed to `stderr`.
pub async fn serve_stdio<D: GraphDriver + 'static, L: LlmClient + 'static>(
    engine: Arc<TemporalEngine<D, L>>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut guard = temporalgraph_core::telemetry::init_stdio_telemetry("temporalgraph-mcp");
    let server = TemporalGraphMcp::new(engine);
    let running = server.serve(rmcp::transport::stdio()).await?;
    let res = running.waiting().await;
    guard.shutdown();
    res?;
    Ok(())
}

/// Builds a Streamable HTTP [`StreamableHttpService`] for [`TemporalGraphMcp`].
#[cfg(feature = "streamable-http")]
pub fn streamable_http_service<D: GraphDriver + 'static, L: LlmClient + 'static>(
    engine: Arc<TemporalEngine<D, L>>,
    config: StreamableHttpServerConfig,
) -> StreamableHttpService<TemporalGraphMcp<D, L>, LocalSessionManager> {
    StreamableHttpService::new(
        move || Ok(TemporalGraphMcp::new(engine.clone())),
        Arc::new(LocalSessionManager::default()),
        config,
    )
}
