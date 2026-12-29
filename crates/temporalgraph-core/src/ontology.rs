//! Declarative RON-friendly entity and edge ontologies with parent-type hierarchies.

use std::collections::{BTreeSet, HashMap, VecDeque};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::llm::ExtractionResult;

/// Declarative entity type specification, supporting optional parent inheritance
/// (analogous to `__parent_entity_type__`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EntityTypeSpec {
    /// Canonical entity type name (e.g., `"Employee"`).
    pub name: String,
    /// Optional parent entity type name (e.g., `"Person"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_type: Option<String>,
    /// Human-readable description injected into extraction prompts.
    #[serde(default)]
    pub description: String,
    /// Optional required attribute keys for validation.
    #[serde(default)]
    pub required_attributes: Vec<String>,
}

/// Declarative edge/relation type specification, supporting optional parent inheritance
/// (analogous to `__parent_edge_type__`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EdgeTypeSpec {
    /// Canonical relation name (e.g., `"MANAGES"`).
    pub name: String,
    /// Optional parent relation name (e.g., `"RELATES_TO"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_type: Option<String>,
    /// Human-readable description injected into extraction prompts.
    #[serde(default)]
    pub description: String,
    /// Allowed source entity types (empty means any).
    #[serde(default)]
    pub source_types: Vec<String>,
    /// Allowed target entity types (empty means any).
    #[serde(default)]
    pub target_types: Vec<String>,
}

/// Declarative RON-serializable ontology schema for entity and edge types.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OntologySchema {
    /// Registered entity type definitions.
    #[serde(default)]
    pub entity_types: Vec<EntityTypeSpec>,
    /// Registered edge type definitions.
    #[serde(default)]
    pub edge_types: Vec<EdgeTypeSpec>,
}

const DEFAULT_ONTOLOGY_RON: &str = include_str!("../../../config/default_ontology.ron");

impl OntologySchema {
    /// Loads the built-in Graphiti Core 1.0 default ontology pack
    /// (`Preference`, `Requirement`, `Procedure`, `Location`, `Event`,
    /// `Organization`, `Document`, `Topic`, `Object`).
    pub fn default_pack() -> Result<Self, CoreError> {
        ron::from_str(DEFAULT_ONTOLOGY_RON).map_err(|e| {
            CoreError::InvalidInput(format!(
                "failed to parse built-in default ontology RON: {e}"
            ))
        })
    }
    /// Expands `target_type` to include itself and all transitive child entity types.
    ///
    /// For example, if `Employee` has `parent_type: Some("Person")`, then
    /// `expand_entity_type("Person")` returns `["Person", "Employee"]`.
    pub fn expand_entity_type(&self, target_type: &str) -> Vec<String> {
        let mut children: HashMap<&str, Vec<&str>> = HashMap::new();
        for spec in &self.entity_types {
            if let Some(parent) = spec.parent_type.as_deref() {
                children.entry(parent).or_default().push(spec.name.as_str());
            }
        }
        expand_hierarchy(target_type, &children)
    }

    /// Expands `target_type` to include itself and all transitive child edge types.
    pub fn expand_edge_type(&self, target_type: &str) -> Vec<String> {
        let mut children: HashMap<&str, Vec<&str>> = HashMap::new();
        for spec in &self.edge_types {
            if let Some(parent) = spec.parent_type.as_deref() {
                children.entry(parent).or_default().push(spec.name.as_str());
            }
        }
        expand_hierarchy(target_type, &children)
    }

    /// Returns `true` if `labels` contains `target_type` or any subtype of `target_type`.
    pub fn matches_entity_type(&self, labels: &[String], target_type: &str) -> bool {
        let allowed = self.expand_entity_type(target_type);
        labels.iter().any(|l| allowed.iter().any(|a| a == l))
    }

    /// Returns `true` if `edge_name` equals `target_type` or any subtype of `target_type`.
    pub fn matches_edge_type(&self, edge_name: &str, target_type: &str) -> bool {
        self.expand_edge_type(target_type)
            .iter()
            .any(|a| a == edge_name)
    }

    /// Validates an [`ExtractionResult`] against registered `required_attributes`
    /// when entity labels match a declared [`EntityTypeSpec`].
    pub fn validate_extraction(&self, result: &ExtractionResult) -> Result<(), CoreError> {
        for entity in &result.entities {
            for spec in &self.entity_types {
                if entity.labels.iter().any(|l| l == &spec.name) {
                    for req in &spec.required_attributes {
                        if entity.attributes.get(req).is_none() {
                            return Err(CoreError::InvalidInput(format!(
                                "entity '{}' of type '{}' missing required attribute '{}'",
                                entity.name, spec.name, req
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Renders concise ontology instructions suitable for LLM extraction prompts.
    pub fn to_prompt_instructions(&self) -> String {
        if self.entity_types.is_empty() && self.edge_types.is_empty() {
            return String::new();
        }
        let mut out = String::from("Allowed Ontology Types:\n");
        if !self.entity_types.is_empty() {
            out.push_str("Entity types:\n");
            for e in &self.entity_types {
                let parent = e
                    .parent_type
                    .as_deref()
                    .map(|p| format!(" (parent: {p})"))
                    .unwrap_or_default();
                out.push_str(&format!("- {}{}: {}\n", e.name, parent, e.description));
            }
        }
        if !self.edge_types.is_empty() {
            out.push_str("Edge types:\n");
            for e in &self.edge_types {
                let parent = e
                    .parent_type
                    .as_deref()
                    .map(|p| format!(" (parent: {p})"))
                    .unwrap_or_default();
                out.push_str(&format!("- {}{}: {}\n", e.name, parent, e.description));
            }
        }
        out
    }
}

fn expand_hierarchy(root: &str, children: &HashMap<&str, Vec<&str>>) -> Vec<String> {
    let mut visited = BTreeSet::new();
    let mut out = Vec::new();
    let mut queue = VecDeque::new();
    visited.insert(root.to_string());
    queue.push_back(root.to_string());
    while let Some(curr) = queue.pop_front() {
        if let Some(kids) = children.get(curr.as_str()) {
            for kid in kids {
                let k = (*kid).to_string();
                if visited.insert(k.clone()) {
                    queue.push_back(k);
                }
            }
        }
        out.push(curr);
    }
    out
}
