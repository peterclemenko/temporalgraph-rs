use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use reqwest::StatusCode;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use temporalgraph_core::{
    ContradictionDecision, CoreError, EntityEdge, EntityNode, EpisodicNode, ExtractedEdge,
    ExtractionResult, LlmClient, OntologySchema,
};

use crate::config::LlmEndpointConfig;
use crate::error::LlmError;
use crate::traits::{Embedder, LlmExtractor, LlmResponse, TokenUsage};

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat<'a>>,
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: String,
}

#[derive(Debug, Serialize)]
struct ResponseFormat<'a> {
    r#type: &'a str,
    json_schema: JsonSchemaSpec<'a>,
}

#[derive(Debug, Serialize)]
struct JsonSchemaSpec<'a> {
    name: &'a str,
    strict: bool,
    schema: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    #[serde(default)]
    model: Option<String>,
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ApiUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Debug, Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ApiUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    #[serde(default)]
    total_tokens: u64,
}

#[derive(Debug, Serialize)]
struct EmbeddingsRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Debug, Deserialize)]
struct EmbeddingsResponse {
    #[serde(default)]
    model: Option<String>,
    data: Vec<EmbeddingDatum>,
    #[serde(default)]
    usage: Option<ApiUsage>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingDatum {
    index: usize,
    embedding: Vec<f32>,
}

/// Cumulative token usage counters tracked across all requests on a client instance.
#[derive(Debug, Default)]
pub struct CumulativeUsage {
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    total_tokens: AtomicU64,
}

impl CumulativeUsage {
    fn record(&self, usage: &TokenUsage) {
        self.prompt_tokens
            .fetch_add(usage.prompt_tokens, Ordering::Relaxed);
        self.completion_tokens
            .fetch_add(usage.completion_tokens, Ordering::Relaxed);
        self.total_tokens
            .fetch_add(usage.total_tokens, Ordering::Relaxed);
    }

    /// Returns a snapshot of cumulative token usage.
    pub fn snapshot(&self) -> TokenUsage {
        TokenUsage {
            prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            completion_tokens: self.completion_tokens.load(Ordering::Relaxed),
            total_tokens: self.total_tokens.load(Ordering::Relaxed),
            model: None,
        }
    }
}

/// OpenAI-compatible HTTP client supporting OpenAI, Ollama (`/v1`), and local inference servers.
pub struct OpenAiCompatibleClient {
    config: LlmEndpointConfig,
    http: reqwest::Client,
    usage: CumulativeUsage,
}

impl OpenAiCompatibleClient {
    /// Creates a new [`OpenAiCompatibleClient`] from an [`LlmEndpointConfig`].
    pub fn new(config: LlmEndpointConfig) -> Result<Self, LlmError> {
        config.validate()?;
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.timeout_ms))
            .build()?;
        Ok(Self {
            config,
            http,
            usage: CumulativeUsage::default(),
        })
    }

    /// Returns a snapshot of cumulative [`TokenUsage`] across all calls made by this client.
    pub fn cumulative_usage(&self) -> TokenUsage {
        self.usage.snapshot()
    }

    /// Returns the underlying [`LlmEndpointConfig`].
    pub fn config(&self) -> &LlmEndpointConfig {
        &self.config
    }

    fn endpoint_url(&self, path: &str) -> String {
        let base = self.config.base_url.trim_end_matches('/');
        let suffix = path.trim_start_matches('/');
        format!("{base}/{suffix}")
    }

    fn is_retryable_status(status: StatusCode) -> bool {
        status == StatusCode::TOO_MANY_REQUESTS
            || status == StatusCode::REQUEST_TIMEOUT
            || status.is_server_error()
    }

    fn status_class(status: StatusCode) -> &'static str {
        if status == StatusCode::TOO_MANY_REQUESTS {
            "429"
        } else if status.is_server_error() {
            "5xx"
        } else {
            "4xx"
        }
    }

    fn parse_retry_after_ms(
        headers: &reqwest::header::HeaderMap,
        max_backoff_ms: u64,
    ) -> Option<u64> {
        let raw = headers
            .get(reqwest::header::RETRY_AFTER)?
            .to_str()
            .ok()?
            .trim();
        let secs: u64 = raw.parse().ok()?;
        Some(secs.saturating_mul(1000).min(max_backoff_ms))
    }

    fn apply_jitter(backoff_ms: u64, attempt: u32) -> u64 {
        let quarter = (backoff_ms / 4).max(1);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| u64::from(d.subsec_nanos()));
        let jitter = (nanos ^ u64::from(attempt).wrapping_mul(2654435761)) % (quarter + 1);
        backoff_ms.saturating_add(jitter)
    }

    async fn post_with_retry<Req: Serialize, Resp: DeserializeOwned>(
        &self,
        url: &str,
        body: &Req,
    ) -> Result<Resp, LlmError> {
        let max_attempts = self.config.max_retries.saturating_add(1);
        let mut backoff_ms = self.config.initial_backoff_ms.max(1);
        let api_key = self.config.resolve_api_key();

        for attempt in 1..=max_attempts {
            let mut req = self.http.post(url).json(body);
            if let Some(key) = &api_key {
                req = req.bearer_auth(key);
            }

            match req.send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        let parsed = resp.json::<Resp>().await?;
                        return Ok(parsed);
                    }

                    let retry_after =
                        Self::parse_retry_after_ms(resp.headers(), self.config.max_backoff_ms);
                    let body_text = resp.text().await.unwrap_or_default();
                    if Self::is_retryable_status(status) && attempt < max_attempts {
                        let wait_ms = retry_after
                            .unwrap_or_else(|| Self::apply_jitter(backoff_ms, attempt))
                            .min(self.config.max_backoff_ms.max(backoff_ms));
                        tracing::warn!(
                            attempt,
                            max_attempts,
                            status = status.as_u16(),
                            status_class = Self::status_class(status),
                            backoff_ms = wait_ms,
                            "retryable LLM API status"
                        );
                        tokio::time::sleep(Duration::from_millis(wait_ms)).await;
                        backoff_ms = (backoff_ms.saturating_mul(2)).min(self.config.max_backoff_ms);
                        continue;
                    }

                    if Self::is_retryable_status(status) {
                        return Err(LlmError::RetriesExhausted {
                            attempts: max_attempts,
                            last_error: format!("HTTP {}: {}", status.as_u16(), body_text),
                        });
                    }

                    return Err(LlmError::ApiStatus {
                        status: status.as_u16(),
                        body: body_text,
                    });
                }
                Err(err) => {
                    let is_transient = err.is_timeout() || err.is_connect() || err.is_request();
                    if is_transient && attempt < max_attempts {
                        let wait_ms = Self::apply_jitter(backoff_ms, attempt)
                            .min(self.config.max_backoff_ms.max(backoff_ms));
                        tracing::warn!(
                            attempt,
                            max_attempts,
                            status_class = "transient",
                            backoff_ms = wait_ms,
                            error = %err,
                            "transient LLM HTTP error"
                        );
                        tokio::time::sleep(Duration::from_millis(wait_ms)).await;
                        backoff_ms = (backoff_ms.saturating_mul(2)).min(self.config.max_backoff_ms);
                        continue;
                    }
                    if is_transient {
                        return Err(LlmError::RetriesExhausted {
                            attempts: max_attempts,
                            last_error: err.to_string(),
                        });
                    }
                    return Err(LlmError::Http(err));
                }
            }
        }

        Err(LlmError::RetriesExhausted {
            attempts: max_attempts,
            last_error: "unknown error".to_string(),
        })
    }
}

fn strip_markdown_json_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(open_idx) = trimmed.find("```") {
        let after_open = &trimmed[open_idx + 3..];
        if let Some(close_rel) = after_open.rfind("```") {
            let mut inner = after_open[..close_rel].trim_start();
            // Strip optional language tag (e.g., `json`, `JSON`) on the opening fence line.
            if let Some(nl) = inner.find('\n') {
                let first_line = inner[..nl].trim();
                if first_line.eq_ignore_ascii_case("json") || first_line.is_empty() {
                    inner = &inner[nl + 1..];
                }
            } else if inner.len() >= 4 && inner[..4].eq_ignore_ascii_case("json") {
                inner = &inner[4..];
            }
            return inner.trim();
        }
    }
    trimmed
}

#[async_trait]
impl LlmExtractor for OpenAiCompatibleClient {
    async fn extract_structured<T>(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        schema_name: &str,
    ) -> Result<LlmResponse<T>, LlmError>
    where
        T: DeserializeOwned + JsonSchema + Send,
    {
        let schema = schemars::schema_for!(T);
        let schema_json = serde_json::to_value(&schema)?;

        let system_content = format!(
            "{system_prompt}\n\nJSON Schema ({schema_name}):\n{}",
            serde_json::to_string(&schema_json)?
        );

        let response_format = if self.config.use_json_schema_response_format {
            Some(ResponseFormat {
                r#type: "json_schema",
                json_schema: JsonSchemaSpec {
                    name: schema_name,
                    strict: true,
                    schema: schema_json,
                },
            })
        } else {
            None
        };

        let request = ChatCompletionRequest {
            model: &self.config.chat_model,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: system_content,
                },
                ChatMessage {
                    role: "user",
                    content: user_prompt.to_string(),
                },
            ],
            temperature: self.config.temperature,
            response_format,
        };

        let url = self.endpoint_url("chat/completions");
        let resp: ChatCompletionResponse = self.post_with_retry(&url, &request).await?;

        let usage = resp.usage.map(|u| {
            let tu = TokenUsage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
                model: resp.model.clone(),
            };
            self.usage.record(&tu);
            tu
        });

        let content = resp
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .ok_or_else(|| {
                LlmError::SchemaValidation("response contained no choice content".to_string())
            })?;

        let json_slice = strip_markdown_json_fences(&content);
        let parsed: T = serde_json::from_str(json_slice).map_err(|err| {
            LlmError::SchemaValidation(format!(
                "output failed schema '{schema_name}' validation: {err}"
            ))
        })?;

        Ok(LlmResponse {
            data: parsed,
            usage,
        })
    }
}

#[async_trait]
impl Embedder for OpenAiCompatibleClient {
    async fn embed_one(&self, text: &str) -> Result<LlmResponse<Vec<f32>>, LlmError> {
        let batch = self.embed_batch(&[text.to_string()]).await?;
        let vec = batch.data.into_iter().next().ok_or_else(|| {
            LlmError::SchemaValidation("embeddings response contained no vectors".to_string())
        })?;
        Ok(LlmResponse {
            data: vec,
            usage: batch.usage,
        })
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<LlmResponse<Vec<Vec<f32>>>, LlmError> {
        if texts.is_empty() {
            return Ok(LlmResponse {
                data: Vec::new(),
                usage: None,
            });
        }
        let model = self
            .config
            .embedding_model
            .as_deref()
            .ok_or_else(|| LlmError::Config("embedding_model is not configured".to_string()))?;

        let request = EmbeddingsRequest {
            model,
            input: texts,
        };
        let url = self.endpoint_url("embeddings");
        let resp: EmbeddingsResponse = self.post_with_retry(&url, &request).await?;

        let usage = resp.usage.map(|u| {
            let tu = TokenUsage {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                total_tokens: u.total_tokens,
                model: resp.model.clone(),
            };
            self.usage.record(&tu);
            tu
        });

        let mut items = resp.data;
        items.sort_by_key(|d| d.index);
        if items.len() != texts.len() {
            return Err(LlmError::SchemaValidation(format!(
                "expected {} embeddings, got {}",
                texts.len(),
                items.len()
            )));
        }

        Ok(LlmResponse {
            data: items.into_iter().map(|d| d.embedding).collect(),
            usage,
        })
    }
}

impl OpenAiCompatibleClient {
    /// Summarizes a community's member entities using `config.prompts.community_*` or defaults.
    pub async fn summarize_community(
        &self,
        group_id: &str,
        member_names: &[String],
    ) -> Result<LlmResponse<CommunitySummaryOutput>, LlmError> {
        let default_sys = "You are a knowledge graph community summarizer. \
            Produce a concise summary for the entity cluster. \
            Respond strictly with JSON matching the provided schema.";
        let sys = self
            .config
            .prompts
            .community_system
            .as_deref()
            .unwrap_or(default_sys);
        let members_str = member_names.join(", ");
        let mut user = match &self.config.prompts.community_user {
            Some(tpl) => tpl
                .replace("{{group_id}}", group_id)
                .replace("{{members}}", &members_str),
            None => serde_json::json!({
                "group_id": group_id,
                "members": member_names,
            })
            .to_string(),
        };
        if !user.contains(group_id) {
            user.push_str(&format!("\n[group_id: {group_id}]"));
        }
        self.extract_structured(sys, &user, "community_summary")
            .await
    }

    /// Extracts entities and edges using `config.prompts.extract_*` (or defaults)
    /// while preserving `group_id`, `reference_time`, and strict schema validation.
    pub async fn extract_episode_with_prompts(
        &self,
        episode: &EpisodicNode,
        existing_entities: &[EntityNode],
        ontology: Option<&OntologySchema>,
    ) -> Result<LlmResponse<ExtractionResult>, LlmError> {
        let prompts = &self.config.prompts;
        if prompts.extract_system.is_none() && prompts.extract_user.is_none() {
            return LlmExtractor::extract_episode_with_ontology(
                self,
                episode,
                existing_entities,
                ontology,
            )
            .await;
        }

        let ref_time = episode.valid_at.to_rfc3339();
        let ontology_hint = ontology
            .map(OntologySchema::to_prompt_instructions)
            .filter(|s| !s.is_empty())
            .unwrap_or_default();
        let known_names: Vec<&str> = existing_entities.iter().map(|e| e.name.as_str()).collect();
        let known_json = serde_json::to_string(&known_names)?;

        let default_sys = format!(
            "You are a bi-temporal knowledge graph extraction engine. \
             Extract canonical entities and factual edges from the episode. \
             Resolve all relative temporal expressions deterministically to ISO-8601 RFC 3339 \
             timestamps anchored to reference_time ({ref_time}). \
             Respond strictly with JSON matching the provided schema."
        );
        let mut sys = prompts
            .extract_system
            .as_deref()
            .unwrap_or(&default_sys)
            .to_string();
        if !sys.contains(&ref_time) {
            sys.push_str(&format!(
                "\nAnchor relative dates to reference_time: {ref_time}."
            ));
        }
        if !ontology_hint.is_empty() {
            sys.push_str(&format!("\n\n{ontology_hint}"));
        }

        let mut user = match &prompts.extract_user {
            Some(tpl) => tpl
                .replace("{{episode_name}}", &episode.name)
                .replace("{{group_id}}", &episode.group_id)
                .replace("{{reference_time}}", &ref_time)
                .replace("{{known_entities}}", &known_json)
                .replace("{{content}}", &episode.content)
                .replace("{{ontology}}", &ontology_hint),
            None => serde_json::json!({
                "group_id": episode.group_id,
                "episode_name": episode.name,
                "source": episode.source,
                "source_description": episode.source_description,
                "reference_time": episode.valid_at,
                "known_entities": known_names,
                "content": episode.content,
            })
            .to_string(),
        };
        if !user.contains(&episode.group_id) {
            user.push_str(&format!("\n[group_id: {}]", episode.group_id));
        }
        if !user.contains(&ref_time) {
            user.push_str(&format!("\n[reference_time: {ref_time}]"));
        }

        self.extract_structured(&sys, &user, "extraction_result")
            .await
    }

    async fn detect_contradictions_with_prompts(
        &self,
        new_edge: &ExtractedEdge,
        new_valid_at: DateTime<Utc>,
        existing_edges: &[EntityEdge],
    ) -> Result<LlmResponse<ContradictionDecision>, LlmError> {
        let prompts = &self.config.prompts;
        if prompts.contradiction_system.is_none() && prompts.contradiction_user.is_none() {
            return LlmExtractor::detect_contradictions(
                self,
                new_edge,
                new_valid_at,
                existing_edges,
            )
            .await;
        }
        if existing_edges.is_empty() {
            return Ok(LlmResponse {
                data: ContradictionDecision::default(),
                usage: None,
            });
        }

        let valid_str = new_valid_at.to_rfc3339();
        let default_sys = "You are a temporal contradiction detector. \
            Given a newly asserted fact and existing facts, return the UUIDs of existing facts \
            that are superseded or contradicted by the new fact. \
            Respond strictly with JSON matching the provided schema.";
        let sys = prompts
            .contradiction_system
            .as_deref()
            .unwrap_or(default_sys);

        let candidates: Vec<serde_json::Value> = existing_edges
            .iter()
            .map(|e| {
                serde_json::json!({
                    "uuid": e.uuid,
                    "relation": e.name,
                    "fact": e.fact,
                    "valid_at": e.valid_at,
                    "invalid_at": e.invalid_at,
                })
            })
            .collect();
        let candidates_json = serde_json::to_string(&candidates)?;
        let mut user = match &prompts.contradiction_user {
            Some(tpl) => tpl
                .replace("{{new_fact}}", &new_edge.fact)
                .replace("{{new_valid_at}}", &valid_str)
                .replace("{{candidates}}", &candidates_json),
            None => serde_json::json!({
                "new_fact": {
                    "source": new_edge.source_name,
                    "target": new_edge.target_name,
                    "relation": new_edge.relation_name,
                    "fact": new_edge.fact,
                    "valid_at": new_valid_at,
                },
                "existing_facts": candidates,
            })
            .to_string(),
        };
        if !user.contains(&valid_str) {
            user.push_str(&format!("\n[new_valid_at: {valid_str}]"));
        }

        self.extract_structured(sys, &user, "contradiction_decision")
            .await
    }
}

/// Structured output schema for [`OpenAiCompatibleClient::summarize_community`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CommunitySummaryOutput {
    /// Concise summary of the community.
    pub summary: String,
}

#[async_trait]
impl LlmClient for OpenAiCompatibleClient {
    async fn extract_episode(
        &self,
        episode: &EpisodicNode,
        existing_entities: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError> {
        let resp = self
            .extract_episode_with_prompts(episode, existing_entities, None)
            .await
            .map_err(CoreError::from)?;
        Ok(resp.data)
    }

    async fn detect_contradictions(
        &self,
        new_edge: &ExtractedEdge,
        new_valid_at: DateTime<Utc>,
        existing_edges: &[EntityEdge],
    ) -> Result<ContradictionDecision, CoreError> {
        let resp = self
            .detect_contradictions_with_prompts(new_edge, new_valid_at, existing_edges)
            .await
            .map_err(CoreError::from)?;
        Ok(resp.data)
    }

    async fn embed(&self, text: &str) -> Result<Option<Vec<f32>>, CoreError> {
        if self.config.embedding_model.is_none() {
            return Ok(None);
        }
        let resp = self.embed_one(text).await.map_err(CoreError::from)?;
        Ok(Some(resp.data))
    }
}
