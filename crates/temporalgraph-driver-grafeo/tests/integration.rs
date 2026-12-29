#![cfg(feature = "integration-tests")]

use temporalgraph_core::{EpisodeSource, EpisodicNode, GraphDriver};
use temporalgraph_driver_grafeo::{GrafeoConfig, GrafeoDriver};
use uuid::Uuid;

#[tokio::test]
async fn grafeo_embedded_roundtrip() {
    let driver = GrafeoDriver::open(GrafeoConfig::default()).expect("open grafeo driver");
    driver.health_check().await.expect("health_check");

    let ep = EpisodicNode {
        uuid: Uuid::new_v4(),
        group_id: "g1".to_string(),
        name: "ep".to_string(),
        source: EpisodeSource::Text,
        source_description: "test".to_string(),
        content: "hello".to_string(),
        valid_at: chrono::Utc::now(),
        invalid_at: None,
        created_at: chrono::Utc::now(),
        expired_at: None,
        entity_edges: Vec::new(),
    };
    driver.save_episode(&ep).await.expect("save_episode");
    let fetched = driver
        .get_episode("g1", ep.uuid)
        .await
        .expect("get_episode")
        .expect("episode exists");
    assert_eq!(fetched.uuid, ep.uuid);
}
