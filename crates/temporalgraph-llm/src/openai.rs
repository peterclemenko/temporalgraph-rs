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
    ExtractionResult, LlmClient,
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
        matches!(
            status,
            StatusCode::REQUEST_TIMEOUT
                | StatusCode::TOO_MANY_REQUESTS
                | StatusCode::INTERNAL_SERVER_ERROR
                | StatusCode::BAD_GATEWAY
                | StatusCode::SERVICE_UNAVAILABLE
                | StatusCode::GATEWAY_TIMEOUT
        )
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

                    let body_text = resp.text().await.unwrap_or_default();
                    if Self::is_retryable_status(status) && attempt < max_attempts {
                        tracing::warn!(
                            attempt,
                            max_attempts,
                            status = status.as_u16(),
                            "retryable LLM API status, backing off {}ms",
                            backoff_ms
                        );
                        tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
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
                        tracing::warn!(
                            attempt,
                            max_attempts,
                            error = %err,
                            "transient LLM HTTP error, backing off {}ms",
                            backoff_ms
                        );
                        tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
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
    if let Some(rest) = trimmed.strip_prefix("```json") {
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(inner) = rest.strip_suffix("```") {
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

#[async_trait]
impl LlmClient for OpenAiCompatibleClient {
    async fn extract_episode(
        &self,
        episode: &EpisodicNode,
        existing_entities: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError> {
        let resp = LlmExtractor::extract_episode(self, episode, existing_entities)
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
        let resp =
            LlmExtractor::detect_contradictions(self, new_edge, new_valid_at, existing_edges)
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
