use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use rmcp::ServerHandler;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::ReadResourceRequestParams;
use temporalgraph_core::{
    ContradictionDecision, CoreError, EntityEdge, EntityNode, EpisodicNode, ExtractedEdge,
    ExtractedEntity, ExtractionResult, GraphDriver, InMemoryGraphDriver, LlmClient, TemporalEngine,
};
use temporalgraph_mcp::{
    MemoryAddEpisodeParams, MemoryEntityHistoryParams, MemoryInvalidateFactParams,
    MemoryNeighborsParams, MemorySearchParams, TemporalGraphMcp,
};

struct SimpleLlm;

#[async_trait]
impl LlmClient for SimpleLlm {
    async fn extract_episode(
        &self,
        _episode: &EpisodicNode,
        _existing_entities: &[EntityNode],
    ) -> Result<ExtractionResult, CoreError> {
        Ok(ExtractionResult {
            entities: vec![
                ExtractedEntity {
                    name: "Alice".to_string(),
                    labels: vec!["Person".to_string()],
                    summary: "Engineer".to_string(),
                    attributes: serde_json::json!({}),
                },
                ExtractedEntity {
                    name: "Acme".to_string(),
                    labels: vec!["Organization".to_string()],
                    summary: "Company".to_string(),
                    attributes: serde_json::json!({}),
                },
            ],
            edges: vec![ExtractedEdge {
                source_name: "Alice".to_string(),
                target_name: "Acme".to_string(),
                relation_name: "WORKS_AT".to_string(),
                fact: "Alice works at Acme".to_string(),
                valid_at: None,
                invalid_at: None,
                attributes: serde_json::json!({}),
            }],
        })
    }

    async fn detect_contradictions(
        &self,
        _new_edge: &ExtractedEdge,
        _new_valid_at: DateTime<Utc>,
        _existing_edges: &[EntityEdge],
    ) -> Result<ContradictionDecision, CoreError> {
        Ok(ContradictionDecision::default())
    }

    async fn embed(&self, _text: &str) -> Result<Option<Vec<f32>>, CoreError> {
        Ok(None)
    }
}

#[tokio::test]
async fn mcp_tools_and_error_mapping_work() {
    let driver = Arc::new(InMemoryGraphDriver::new());
    let llm = Arc::new(SimpleLlm);
    let engine = Arc::new(TemporalEngine::new(driver, llm));
    let mcp = TemporalGraphMcp::new(engine);

    let info = mcp.get_info();
    assert!(info.capabilities.tools.is_some());
    assert!(info.capabilities.resources.is_some());

    // Invalid UUID maps to actionable tool error (is_error == Some(true)) rather than protocol error.
    let bad = mcp
        .memory_invalidate_fact(Parameters(MemoryInvalidateFactParams {
            tenant_id: None,
            group_id: "g1".to_string(),
            edge_uuid: "not-a-uuid".to_string(),
            invalid_at: None,
        }))
        .await
        .unwrap();
    assert_eq!(bad.is_error, Some(true));

    // Add episode
    let add_res = mcp
        .memory_add_episode(Parameters(MemoryAddEpisodeParams {
            uuid: None,
            tenant_id: None,
            group_id: "g1".to_string(),
            name: "ep1".to_string(),
            source: Some("text".to_string()),
            source_description: None,
            content: "Alice works at Acme".to_string(),
            reference_time: Some("2024-01-15T00:00:00Z".to_string()),
        }))
        .await
        .unwrap();
    assert_ne!(add_res.is_error, Some(true));

    // Search with as_of
    let search_res = mcp
        .memory_search(Parameters(MemorySearchParams {
            tenant_id: None,
            group_id: "g1".to_string(),
            query: "Alice Acme".to_string(),
            limit: Some(5),
            as_of: Some("2024-02-01T00:00:00Z".to_string()),
            tx_as_of: None,
            center_node_uuid: None,
            edge_names: None,
            include_invalid: None,
        }))
        .await
        .unwrap();
    assert_ne!(search_res.is_error, Some(true));

    // Entity history
    let hist_res = mcp
        .memory_entity_history(Parameters(MemoryEntityHistoryParams {
            group_id: "g1".to_string(),
            entity_uuid: None,
            entity_name: Some("Alice".to_string()),
            as_of: None,
        }))
        .await
        .unwrap();
    assert_ne!(hist_res.is_error, Some(true));

    // Neighbors (invalid UUID -> tool error)
    let neigh_bad = mcp
        .memory_neighbors(Parameters(MemoryNeighborsParams {
            group_id: "g1".to_string(),
            center_node_uuid: "bad".to_string(),
            max_hops: Some(1),
            as_of: None,
        }))
        .await
        .unwrap();
    assert_eq!(neigh_bad.is_error, Some(true));
}

#[test]
fn resource_uri_types_compile() {
    let _ = ReadResourceRequestParams::new("temporalgraph://g1/episodes");
}

#[tokio::test]
async fn mcp_core10_tools_work() {
    use temporalgraph_mcp::{
        MemoryBuildCommunitiesParams, MemoryDeleteEpisodeParams, MemoryDeleteGroupParams,
        MemorySearchEpisodesParams, MemorySearchNodesParams, MemoryUpdateEdgeParams,
        MemoryUpdateEntityParams,
    };

    let driver = Arc::new(InMemoryGraphDriver::new());
    let engine = Arc::new(TemporalEngine::new(driver.clone(), Arc::new(SimpleLlm)));
    let mcp = TemporalGraphMcp::new(engine);

    let add = mcp
        .memory_add_episode(Parameters(MemoryAddEpisodeParams {
            uuid: None,
            tenant_id: None,
            group_id: "g-mcp-c10".to_string(),
            name: "ep-mcp".to_string(),
            source: Some("message".to_string()),
            source_description: None,
            content: "Alice works at Acme".to_string(),
            reference_time: Some("2024-01-15T00:00:00Z".to_string()),
        }))
        .await
        .unwrap();
    let add_val: serde_json::Value =
        serde_json::from_str(add.content[0].as_text().unwrap().text.as_str()).unwrap();
    let ep_uuid = add_val["episode_uuid"].as_str().unwrap().to_string();

    let alice = driver
        .find_entity_by_name("g-mcp-c10", "Alice")
        .await
        .unwrap()
        .unwrap();
    let edge_uuid = driver
        .get_entity_edges("g-mcp-c10", alice.uuid)
        .await
        .unwrap()[0]
        .uuid;

    let upd_ent = mcp
        .memory_update_entity(Parameters(MemoryUpdateEntityParams {
            group_id: "g-mcp-c10".to_string(),
            entity_uuid: alice.uuid.to_string(),
            name: Some("Alice M".to_string()),
            labels: Some(vec!["Employee".to_string()]),
            summary: None,
            attributes: None,
        }))
        .await
        .unwrap();
    assert_ne!(upd_ent.is_error, Some(true));

    let upd_edge = mcp
        .memory_update_edge(Parameters(MemoryUpdateEdgeParams {
            group_id: "g-mcp-c10".to_string(),
            edge_uuid: edge_uuid.to_string(),
            name: None,
            fact: Some("Alice M works at Acme".to_string()),
            attributes: None,
        }))
        .await
        .unwrap();
    assert_ne!(upd_edge.is_error, Some(true));

    let s_nodes = mcp
        .memory_search_nodes(Parameters(MemorySearchNodesParams {
            group_id: "g-mcp-c10".to_string(),
            query: "Alice".to_string(),
            labels: Some(vec!["Employee".to_string()]),
            limit: Some(5),
        }))
        .await
        .unwrap();
    assert_ne!(s_nodes.is_error, Some(true));

    let s_eps = mcp
        .memory_search_episodes(Parameters(MemorySearchEpisodesParams {
            group_id: "g-mcp-c10".to_string(),
            query: "ep-mcp".to_string(),
            limit: Some(5),
        }))
        .await
        .unwrap();
    assert_ne!(s_eps.is_error, Some(true));

    let comm = mcp
        .memory_build_communities(Parameters(MemoryBuildCommunitiesParams {
            group_ids: vec!["g-mcp-c10".to_string()],
        }))
        .await
        .unwrap();
    assert_ne!(comm.is_error, Some(true));

    let del_ep = mcp
        .memory_delete_episode(Parameters(MemoryDeleteEpisodeParams {
            group_id: "g-mcp-c10".to_string(),
            episode_uuid: ep_uuid,
        }))
        .await
        .unwrap();
    assert_ne!(del_ep.is_error, Some(true));

    let del_grp = mcp
        .memory_delete_group(Parameters(MemoryDeleteGroupParams {
            group_id: "g-mcp-c10".to_string(),
        }))
        .await
        .unwrap();
    assert_ne!(del_grp.is_error, Some(true));

    // Blank group_id must return structured invalid_input error
    let blank_err = mcp
        .memory_delete_group(Parameters(MemoryDeleteGroupParams {
            group_id: "   ".to_string(),
        }))
        .await
        .unwrap();
    assert!(
        blank_err.content[0]
            .as_text()
            .unwrap()
            .text
            .contains("invalid_input")
    );
}
