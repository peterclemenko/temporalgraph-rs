use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::LlmError;

fn default_timeout_ms() -> u64 {
    30_000
}

fn default_max_retries() -> u32 {
    3
}

fn default_initial_backoff_ms() -> u64 {
    250
}

fn default_max_backoff_ms() -> u64 {
    4_000
}

fn default_true() -> bool {
    true
}

/// Optional caller-supplied prompt overrides for entity/edge extraction,
/// contradiction detection, and community summarization.
///
/// Overrides replace only the prompt text; JSON output schemas, `group_id` scoping,
/// and `reference_time` / `valid_at` temporal anchors remain strictly enforced.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PromptOverrides {
    /// Custom system prompt for episode entity/edge extraction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract_system: Option<String>,
    /// Custom user prompt template for episode extraction.
    /// Supports `{{episode_name}}`, `{{group_id}}`, `{{reference_time}}`,
    /// `{{known_entities}}`, `{{content}}`, and `{{ontology}}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract_user: Option<String>,
    /// Custom system prompt for contradiction detection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contradiction_system: Option<String>,
    /// Custom user prompt template for contradiction detection.
    /// Supports `{{new_fact}}`, `{{new_valid_at}}`, and `{{candidates}}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contradiction_user: Option<String>,
    /// Custom system prompt for community summarization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub community_system: Option<String>,
    /// Custom user prompt template for community summarization.
    /// Supports `{{group_id}}` and `{{members}}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub community_user: Option<String>,
}

/// Configuration for an OpenAI-compatible chat and embeddings endpoint
/// (supports OpenAI, Ollama `/v1`, vLLM, llama.cpp, LM Studio, etc.).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LlmEndpointConfig {
    /// Base URL including `/v1` (e.g., `"http://localhost:11434/v1"`).
    pub base_url: String,
    /// Optional literal API key.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional environment variable name to read the API key from when `api_key` is `None`.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Chat/completion model name (e.g., `"qwen2.5:14b"` or `"gpt-4o-mini"`).
    pub chat_model: String,
    /// Optional embedding model name; when `None`, embedding calls return `None`.
    #[serde(default)]
    pub embedding_model: Option<String>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Request timeout in milliseconds.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Maximum number of retry attempts after the initial request.
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
    /// Initial exponential backoff delay in milliseconds.
    #[serde(default = "default_initial_backoff_ms")]
    pub initial_backoff_ms: u64,
    /// Maximum exponential backoff delay in milliseconds.
    #[serde(default = "default_max_backoff_ms")]
    pub max_backoff_ms: u64,
    /// Whether to include OpenAI `response_format: { type: "json_schema", ... }` in chat requests.
    #[serde(default = "default_true")]
    pub use_json_schema_response_format: bool,
    /// Optional caller-supplied prompt template overrides.
    #[serde(default)]
    pub prompts: PromptOverrides,
}

impl Default for LlmEndpointConfig {
    fn default() -> Self {
        Self {
            base_url: "http://localhost:11434/v1".to_string(),
            api_key: None,
            api_key_env: Some("OPENAI_API_KEY".to_string()),
            chat_model: "qwen2.5:14b".to_string(),
            embedding_model: Some("nomic-embed-text".to_string()),
            temperature: Some(0.0),
            timeout_ms: default_timeout_ms(),
            max_retries: default_max_retries(),
            initial_backoff_ms: default_initial_backoff_ms(),
            max_backoff_ms: default_max_backoff_ms(),
            use_json_schema_response_format: true,
            prompts: PromptOverrides::default(),
        }
    }
}

impl LlmEndpointConfig {
    /// Resolves the bearer token from `api_key` or `api_key_env`, if configured.
    pub fn resolve_api_key(&self) -> Option<String> {
        if let Some(key) = &self.api_key
            && !key.trim().is_empty()
        {
            return Some(key.clone());
        }
        if let Some(env_name) = &self.api_key_env
            && let Ok(val) = std::env::var(env_name)
            && !val.trim().is_empty()
        {
            return Some(val);
        }
        None
    }

    /// Parses an [`LlmEndpointConfig`] from a RON string.
    pub fn from_ron_str(ron_str: &str) -> Result<Self, LlmError> {
        let cfg: Self = ron::from_str(ron_str)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates configuration fields.
    pub fn validate(&self) -> Result<(), LlmError> {
        if self.base_url.trim().is_empty() {
            return Err(LlmError::Config("base_url must not be empty".to_string()));
        }
        if self.chat_model.trim().is_empty() {
            return Err(LlmError::Config("chat_model must not be empty".to_string()));
        }
        if self.timeout_ms == 0 {
            return Err(LlmError::Config("timeout_ms must be > 0".to_string()));
        }
        Ok(())
    }
}

/// Top-level RON configuration loaded from `config/temporalgraph.ron`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TemporalGraphConfig {
    /// LLM and embedding endpoint configuration.
    pub llm: LlmEndpointConfig,
}

impl TemporalGraphConfig {
    /// Parses a [`TemporalGraphConfig`] from a RON string.
    pub fn from_ron_str(ron_str: &str) -> Result<Self, LlmError> {
        let cfg: Self = ron::from_str(ron_str)?;
        cfg.llm.validate()?;
        Ok(cfg)
    }

    /// Loads and validates a [`TemporalGraphConfig`] from a RON file path (e.g., `config/temporalgraph.ron`).
    pub fn from_ron_file(path: impl AsRef<Path>) -> Result<Self, LlmError> {
        let contents = std::fs::read_to_string(path)?;
        Self::from_ron_str(&contents)
    }
}
