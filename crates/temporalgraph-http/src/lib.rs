//! Axum HTTP REST API for [`TemporalEngine`].
//!
//! Exposes `/healthz`, `/capabilities`, and `/v1/groups/{group_id}/...` endpoints
//! with `Idempotency-Key` support, `tower-http` tracing/CORS/timeout middleware,
//! and RFC 9457 `application/problem+json` error responses.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use temporalgraph_core::{
    CoreError, EpisodeInput, EpisodeSource, GraphDriver, LlmClient, SearchQuery, TemporalEngine,
};
use tower_http::cors::CorsLayer;
use tower_http::timeout::TimeoutLayer;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

/// Configuration for the HTTP router middleware.
#[derive(Debug, Clone)]
pub struct HttpConfig {
    /// Per-request timeout (defaults to 30 seconds).
    pub request_timeout: Duration,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            request_timeout: Duration::from_secs(30),
        }
    }
}

/// RFC 9457 JSON Problem Details response payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProblemDetails {
    /// URI reference identifying the problem type.
    #[serde(rename = "type")]
    pub problem_type: String,
    /// Short, human-readable summary of the problem type.
    pub title: String,
    /// HTTP status code.
    pub status: u16,
    /// Human-readable explanation specific to this occurrence.
    pub detail: String,
}

/// HTTP API error rendered as `application/problem+json`.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    problem_type: &'static str,
    title: &'static str,
    detail: String,
}

impl ApiError {
    fn new(
        status: StatusCode,
        problem_type: &'static str,
        title: &'static str,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            status,
            problem_type,
            title,
            detail: detail.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = ProblemDetails {
            problem_type: self.problem_type.to_string(),
            title: self.title.to_string(),
            status: self.status.as_u16(),
            detail: self.detail,
        };
        (
            self.status,
            [(header::CONTENT_TYPE, "application/problem+json")],
            Json(body),
        )
            .into_response()
    }
}

impl From<CoreError> for ApiError {
    fn from(err: CoreError) -> Self {
        match err {
            CoreError::InvalidInput(msg) => Self::new(
                StatusCode::BAD_REQUEST,
                "urn:temporalgraph:error:invalid-input",
                "Invalid Input",
                msg,
            ),
            CoreError::NotFound {
                kind,
                group_id,
                uuid,
            } => Self::new(
                StatusCode::NOT_FOUND,
                "urn:temporalgraph:error:not-found",
                "Resource Not Found",
                format!("{kind} '{uuid}' not found in group '{group_id}'"),
            ),
            CoreError::Driver(msg) if msg.contains("dimension mismatch") => Self::new(
                StatusCode::BAD_REQUEST,
                "urn:temporalgraph:error:invalid-embedding",
                "Invalid Embedding Dimensions",
                msg,
            ),
            CoreError::Driver(msg) => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "urn:temporalgraph:error:driver",
                "Graph Driver Unavailable",
                msg,
            ),
            CoreError::Llm(msg) => Self::new(
                StatusCode::BAD_GATEWAY,
                "urn:temporalgraph:error:llm",
                "LLM Upstream Error",
                msg,
            ),
            CoreError::Serialization(e) => Self::new(
                StatusCode::BAD_REQUEST,
                "urn:temporalgraph:error:serialization",
                "Serialization Error",
                e.to_string(),
            ),
        }
    }
}

/// Request body for `POST /v1/groups/{group_id}/episodes`.
#[derive(Debug, Deserialize)]
pub struct CreateEpisodeRequest {
    #[serde(default)]
    pub uuid: Option<Uuid>,
    #[serde(default)]
    pub tenant_id: Option<String>,
    pub name: String,
    #[serde(default)]
    pub source: Option<EpisodeSource>,
    #[serde(default)]
    pub source_description: Option<String>,
    pub content: String,
    #[serde(default)]
    pub reference_time: Option<DateTime<Utc>>,
}

/// Request body for `POST /v1/groups/{group_id}/search`.
#[derive(Debug, Deserialize)]
pub struct SearchRequest {
    #[serde(default)]
    pub tenant_id: Option<String>,
    pub query: String,
    #[serde(default)]
    pub query_embedding: Option<Vec<f32>>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub as_of: Option<DateTime<Utc>>,
    #[serde(default)]
    pub tx_as_of: Option<DateTime<Utc>>,
    #[serde(default)]
    pub center_node_uuid: Option<Uuid>,
    #[serde(default)]
    pub edge_names: Option<Vec<String>>,
    #[serde(default)]
    pub include_invalid: Option<bool>,
    #[serde(default)]
    pub rrf_k: Option<f32>,
}

/// Query parameters for `GET /v1/groups/{group_id}/entities/{uuid}/history`.
#[derive(Debug, Deserialize)]
pub struct HistoryQueryParams {
    #[serde(default)]
    pub as_of: Option<DateTime<Utc>>,
}

/// Request body for `POST /v1/groups/{group_id}/edges/{uuid}/invalidate`.
#[derive(Debug, Default, Deserialize)]
pub struct InvalidateEdgeRequest {
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub invalid_at: Option<DateTime<Utc>>,
}

/// Request body for `POST /v1/groups/{group_id}/neighbors`.
#[derive(Debug, Deserialize)]
pub struct NeighborsRequest {
    pub center_node_uuid: Uuid,
    #[serde(default)]
    pub max_hops: Option<usize>,
    #[serde(default)]
    pub as_of: Option<DateTime<Utc>>,
}

/// Request body for `PUT /v1/groups/{group_id}/episodes/{uuid}`.
#[derive(Debug, Default, Deserialize)]
pub struct UpdateEpisodeRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub reference_time: Option<DateTime<Utc>>,
}

/// Request body for `PUT /v1/groups/{group_id}/entities/{uuid}`.
#[derive(Debug, Default, Deserialize)]
pub struct UpdateEntityRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub labels: Option<Vec<String>>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub attributes: Option<serde_json::Value>,
}

/// Request body for `PUT /v1/groups/{group_id}/edges/{uuid}`.
#[derive(Debug, Default, Deserialize)]
pub struct UpdateEdgeRequest {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub fact: Option<String>,
    #[serde(default)]
    pub attributes: Option<serde_json::Value>,
}

/// Query parameters for `DELETE /v1/groups/{group_id}/edges`.
#[derive(Debug, Deserialize)]
pub struct DeleteEdgesQuery {
    pub edge_name: String,
}

/// Request body for `POST /v1/groups/{group_id}/search/nodes`.
#[derive(Debug, Deserialize)]
pub struct SearchNodesRequest {
    pub query: String,
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Request body for `POST /v1/groups/{group_id}/search/episodes`.
#[derive(Debug, Deserialize)]
pub struct SearchEpisodesRequest {
    pub query: String,
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Builds an Axum [`Router`] with default [`HttpConfig`].
pub fn router<D: GraphDriver + 'static, L: LlmClient + 'static>(
    engine: Arc<TemporalEngine<D, L>>,
) -> Router {
    router_with_config(engine, HttpConfig::default())
}

/// Builds an Axum [`Router`] sharing `engine` and configured with `config`.
pub fn router_with_config<D: GraphDriver + 'static, L: LlmClient + 'static>(
    engine: Arc<TemporalEngine<D, L>>,
    config: HttpConfig,
) -> Router {
    Router::new()
        .route("/healthz", get(healthz::<D, L>))
        .route("/capabilities", get(capabilities::<D, L>))
        .route("/v1/groups/{group_id}", delete(delete_group::<D, L>))
        .route("/v1/groups/{group_id}/episodes", post(add_episode::<D, L>))
        .route(
            "/v1/groups/{group_id}/episodes/{uuid}",
            put(update_episode::<D, L>).delete(delete_episode::<D, L>),
        )
        .route("/v1/groups/{group_id}/search", post(search_facts::<D, L>))
        .route(
            "/v1/groups/{group_id}/search/nodes",
            post(search_nodes::<D, L>),
        )
        .route(
            "/v1/groups/{group_id}/search/episodes",
            post(search_episodes::<D, L>),
        )
        .route(
            "/v1/groups/{group_id}/entities/{uuid}",
            put(update_entity::<D, L>),
        )
        .route(
            "/v1/groups/{group_id}/entities/{uuid}/history",
            get(entity_history::<D, L>),
        )
        .route(
            "/v1/groups/{group_id}/edges",
            delete(delete_edges_by_type::<D, L>),
        )
        .route(
            "/v1/groups/{group_id}/edges/{uuid}",
            put(update_edge::<D, L>),
        )
        .route(
            "/v1/groups/{group_id}/edges/{uuid}/invalidate",
            post(invalidate_edge::<D, L>),
        )
        .route("/v1/groups/{group_id}/neighbors", post(neighbors::<D, L>))
        .route(
            "/v1/groups/{group_id}/communities/build",
            post(build_communities::<D, L>),
        )
        .route(
            "/v1/groups/{group_id}/communities",
            get(list_communities::<D, L>),
        )
        .layer(TraceLayer::new_for_http())
        .layer(CorsLayer::permissive())
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            config.request_timeout,
        ))
        .with_state(engine)
}

async fn healthz<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
) -> Result<impl IntoResponse, ApiError> {
    engine.health_check().await?;
    Ok((StatusCode::OK, Json(serde_json::json!({ "status": "ok" }))))
}

async fn capabilities<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
) -> impl IntoResponse {
    (StatusCode::OK, Json(engine.driver().capabilities()))
}

async fn add_episode<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path(group_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<CreateEpisodeRequest>,
) -> Result<Response, ApiError> {
    let header_uuid = if let Some(raw) = headers.get("idempotency-key") {
        let s = raw.to_str().map_err(|_| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                "urn:temporalgraph:error:invalid-header",
                "Invalid Idempotency-Key",
                "Idempotency-Key header must be valid UTF-8",
            )
        })?;
        let parsed = Uuid::parse_str(s.trim()).map_err(|e| {
            ApiError::new(
                StatusCode::BAD_REQUEST,
                "urn:temporalgraph:error:invalid-header",
                "Invalid Idempotency-Key",
                format!("Idempotency-Key header must be a valid UUID: {e}"),
            )
        })?;
        Some(parsed)
    } else {
        None
    };

    let uuid = match (header_uuid, body.uuid) {
        (Some(h), Some(b)) if h != b => {
            return Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "urn:temporalgraph:error:idempotency-mismatch",
                "Idempotency-Key Mismatch",
                "Idempotency-Key header does not match body uuid",
            ));
        }
        (Some(h), _) => Some(h),
        (None, b) => b,
    };

    let input = EpisodeInput {
        uuid,
        tenant_id: body.tenant_id,
        group_id,
        name: body.name,
        source: body.source.unwrap_or(EpisodeSource::Text),
        source_description: body.source_description.unwrap_or_default(),
        content: body.content,
        reference_time: body.reference_time.unwrap_or_else(Utc::now),
    };

    let result = engine.ingest_episode(input).await?;
    tracing::info!(
        group_id = %result.group_id,
        episode_uuid = %result.episode_uuid,
        deduplicated = result.deduplicated,
        "http episode ingested"
    );
    let status = if result.deduplicated {
        StatusCode::OK
    } else {
        StatusCode::CREATED
    };
    Ok((status, Json(result)).into_response())
}

async fn search_facts<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path(group_id): Path<String>,
    Json(body): Json<SearchRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let mut query = SearchQuery::new(group_id, body.query);
    query.tenant_id = body.tenant_id;
    query.query_embedding = body.query_embedding;
    query.limit = body.limit.unwrap_or(10);
    query.as_of = body.as_of;
    query.tx_as_of = body.tx_as_of;
    query.center_node_uuid = body.center_node_uuid;
    query.edge_names = body.edge_names.unwrap_or_default();
    query.include_invalid = body.include_invalid.unwrap_or(false);
    query.rrf_k = body.rrf_k;

    let group_id_log = query.group_id.clone();
    let facts = engine.search(query).await?;
    tracing::info!(
        group_id = %group_id_log,
        result_count = facts.len(),
        "http search completed"
    );
    Ok((StatusCode::OK, Json(facts)))
}

async fn entity_history<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path((group_id, uuid)): Path<(String, Uuid)>,
    Query(params): Query<HistoryQueryParams>,
) -> Result<impl IntoResponse, ApiError> {
    let entity = engine
        .driver()
        .get_entity(&group_id, uuid)
        .await?
        .ok_or_else(|| CoreError::NotFound {
            kind: "entity",
            group_id: group_id.clone(),
            uuid,
        })?;

    let mut edges = engine.driver().get_entity_edges(&group_id, uuid).await?;
    if let Some(t) = params.as_of {
        edges.retain(|e| e.is_valid_at(t));
    }

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({
            "entity": entity,
            "edges": edges,
        })),
    ))
}

async fn invalidate_edge<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path((group_id, uuid)): Path<(String, Uuid)>,
    body: Option<Json<InvalidateEdgeRequest>>,
) -> Result<impl IntoResponse, ApiError> {
    let req = body.map(|Json(b)| b).unwrap_or_default();
    let invalid_at = req.invalid_at.unwrap_or_else(Utc::now);
    engine
        .invalidate_edge(req.tenant_id.as_deref(), &group_id, uuid, invalid_at)
        .await?;

    Ok((
        StatusCode::OK,
        Json(serde_json::json!({
            "invalidated": true,
            "edge_uuid": uuid,
            "group_id": group_id,
            "invalid_at": invalid_at,
        })),
    ))
}

async fn neighbors<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path(group_id): Path<String>,
    Json(body): Json<NeighborsRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let subgraph = engine
        .get_subgraph(
            &group_id,
            body.center_node_uuid,
            body.max_hops.unwrap_or(1),
            body.as_of,
        )
        .await?;
    Ok((StatusCode::OK, Json(subgraph)))
}

async fn update_episode<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path((group_id, uuid)): Path<(String, Uuid)>,
    Json(body): Json<UpdateEpisodeRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let ep = engine
        .update_episode(
            &group_id,
            uuid,
            body.name,
            body.content,
            body.reference_time,
        )
        .await?;
    Ok((StatusCode::OK, Json(ep)))
}

async fn delete_episode<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path((group_id, uuid)): Path<(String, Uuid)>,
) -> Result<impl IntoResponse, ApiError> {
    let deleted = engine.delete_episode(&group_id, uuid).await?;
    Ok((
        StatusCode::OK,
        Json(serde_json::json!({ "deleted": deleted, "uuid": uuid })),
    ))
}

async fn update_entity<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path((group_id, uuid)): Path<(String, Uuid)>,
    Json(body): Json<UpdateEntityRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let entity = engine
        .update_entity(
            &group_id,
            uuid,
            body.name,
            body.labels,
            body.summary,
            body.attributes,
        )
        .await?;
    Ok((StatusCode::OK, Json(entity)))
}

async fn update_edge<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path((group_id, uuid)): Path<(String, Uuid)>,
    Json(body): Json<UpdateEdgeRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let edge = engine
        .update_entity_edge(&group_id, uuid, body.name, body.fact, body.attributes)
        .await?;
    Ok((StatusCode::OK, Json(edge)))
}

async fn delete_edges_by_type<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path(group_id): Path<String>,
    Query(params): Query<DeleteEdgesQuery>,
) -> Result<impl IntoResponse, ApiError> {
    let deleted = engine
        .delete_entity_edges_by_type(&group_id, &params.edge_name)
        .await?;
    Ok((
        StatusCode::OK,
        Json(serde_json::json!({ "deleted": deleted, "edge_name": params.edge_name })),
    ))
}

async fn delete_group<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path(group_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    engine.delete_group(&group_id).await?;
    Ok((
        StatusCode::OK,
        Json(serde_json::json!({ "deleted": true, "group_id": group_id })),
    ))
}

async fn search_nodes<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path(group_id): Path<String>,
    Json(body): Json<SearchNodesRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let nodes = engine
        .search_nodes(
            &group_id,
            &body.query,
            &body.labels,
            body.limit.unwrap_or(10),
        )
        .await?;
    Ok((StatusCode::OK, Json(nodes)))
}

async fn search_episodes<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path(group_id): Path<String>,
    Json(body): Json<SearchEpisodesRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let eps = engine
        .search_episodes(&group_id, &body.query, body.limit.unwrap_or(10))
        .await?;
    Ok((StatusCode::OK, Json(eps)))
}

async fn build_communities<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path(group_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let res = engine.build_communities(&[group_id]).await?;
    Ok((StatusCode::OK, Json(res)))
}

async fn list_communities<D: GraphDriver + 'static, L: LlmClient + 'static>(
    State(engine): State<Arc<TemporalEngine<D, L>>>,
    Path(group_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let comms = engine.list_communities(&group_id, 100).await?;
    Ok((StatusCode::OK, Json(comms)))
}
