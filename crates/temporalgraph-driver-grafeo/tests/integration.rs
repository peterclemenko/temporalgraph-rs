#![cfg(feature = "integration")]

use std::path::PathBuf;
use std::sync::Arc;

use temporalgraph_core::GraphDriver;
use temporalgraph_core::test_support::{
    ContractMockLlm, run_capability_honesty_suite, run_concurrency_contract_suite,
    run_core10_parity_suite, run_differential_parity_suite, run_driver_contract_suite,
    run_edge_case_contract_suite, run_episodic_temporal_suite, run_graphiti_feature_suite,
    run_persistence_reopen_suite,
};
use temporalgraph_driver_grafeo::{GrafeoConfig, GrafeoDriver};
use uuid::Uuid;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("temporalgraph-grafeo-{prefix}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> PathBuf {
        self.0.clone()
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn open_grafeo(dir: PathBuf) -> Arc<GrafeoDriver> {
    Arc::new(
        GrafeoDriver::open(GrafeoConfig {
            data_dir: Some(dir),
            ..Default::default()
        })
        .expect("open grafeo driver"),
    )
}

#[tokio::test]
async fn grafeo_contract_suite() {
    let guard = TempDirGuard::new("contract");
    let driver = open_grafeo(guard.path());
    assert_eq!(driver.capabilities().driver_name, "grafeo");
    run_driver_contract_suite(driver).await;
}

#[tokio::test]
async fn grafeo_concurrency_suite() {
    let guard = TempDirGuard::new("concurrency");
    let driver = open_grafeo(guard.path());
    run_concurrency_contract_suite(driver).await;
}

#[tokio::test]
async fn grafeo_edge_case_suite() {
    let guard = TempDirGuard::new("edge");
    let driver = open_grafeo(guard.path());
    run_edge_case_contract_suite(driver).await;
}

#[tokio::test]
async fn grafeo_capability_honesty_suite() {
    let guard = TempDirGuard::new("caps");
    let driver = open_grafeo(guard.path());
    run_capability_honesty_suite(driver).await;
}

#[tokio::test]
async fn grafeo_persistence_reopen_suite() {
    let guard = TempDirGuard::new("persist");
    let dir = guard.path();
    run_persistence_reopen_suite(|| {
        let d = dir.clone();
        async move { open_grafeo(d) }
    })
    .await;
}

#[tokio::test]
async fn grafeo_graphiti_feature_suite() {
    let guard = TempDirGuard::new("graphiti");
    let driver = open_grafeo(guard.path());
    run_graphiti_feature_suite(driver).await;
}

#[tokio::test]
async fn grafeo_differential_parity_suite() {
    let guard = TempDirGuard::new("diff");
    let driver = open_grafeo(guard.path());
    run_differential_parity_suite(driver).await;
}

#[tokio::test]
async fn grafeo_episodic_temporal_suite() {
    use chrono::{TimeZone, Utc};
    use temporalgraph_core::{EpisodeInput, EpisodeSource, SearchQuery, TemporalEngine};

    let guard = TempDirGuard::new("episodic");
    let dir = guard.path();

    let driver = open_grafeo(dir.clone());
    run_episodic_temporal_suite(driver.clone()).await;

    // Additional reopen check verifying invalidated edges + as_of + tx_as_of survive drop & reopen.
    let group_id = format!("grafeo-reopen-tx-{}", Uuid::new_v4());
    let dt = |y, m, d| Utc.with_ymd_and_hms(y, m, d, 0, 0, 0).unwrap();
    let tx_before_backfill;
    let old_edge_uuid;
    {
        let llm = Arc::new(ContractMockLlm::new(driver.clone(), vec![group_id.clone()]));
        let engine = TemporalEngine::new(driver.clone(), llm);
        engine
            .ingest_episode(EpisodeInput {
                uuid: None,
                tenant_id: Some("t".to_string()),
                group_id: group_id.clone(),
                name: "ep1".to_string(),
                source: EpisodeSource::Message,
                source_description: "hr".to_string(),
                content: "Alice | WORKS_AT | Acme | Alice works at Acme".to_string(),
                reference_time: dt(2024, 1, 15),
            })
            .await
            .expect("ingest ep1");
        let alice = driver
            .find_entity_by_name(&group_id, "Alice")
            .await
            .expect("find Alice")
            .expect("Alice exists");
        old_edge_uuid = driver
            .get_entity_edges(&group_id, alice.uuid)
            .await
            .expect("Alice edges")[0]
            .uuid;
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        tx_before_backfill = Utc::now();
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;

        engine
            .ingest_episode(EpisodeInput {
                uuid: None,
                tenant_id: Some("t".to_string()),
                group_id: group_id.clone(),
                name: "ep2".to_string(),
                source: EpisodeSource::Message,
                source_description: "hr".to_string(),
                content: "Alice | WORKS_AT | Globex | Alice works at Globex".to_string(),
                reference_time: dt(2024, 6, 1),
            })
            .await
            .expect("ingest ep2");

        drop(engine);
        drop(driver);
    }

    let reopened = open_grafeo(dir);
    let old_edge = reopened
        .get_entity_edge(&group_id, old_edge_uuid)
        .await
        .expect("get old_edge after reopen")
        .expect("old_edge survived");
    assert_eq!(old_edge.invalid_at, Some(dt(2024, 6, 1)));
    assert!(old_edge.expired_at.is_some());

    let llm2 = Arc::new(ContractMockLlm::new(
        reopened.clone(),
        vec![group_id.clone()],
    ));
    let engine2 = TemporalEngine::new(reopened, llm2);

    let mut q_as_of = SearchQuery::new(&group_id, "Alice works");
    q_as_of.as_of = Some(dt(2024, 3, 1));
    let res_as_of = engine2.search(q_as_of).await.expect("as_of after reopen");
    assert_eq!(res_as_of[0].edge.fact, "Alice works at Acme");

    let mut q_tx = SearchQuery::new(&group_id, "Alice works");
    q_tx.as_of = Some(dt(2024, 2, 1));
    q_tx.tx_as_of = Some(tx_before_backfill);
    let res_tx = engine2.search(q_tx).await.expect("tx_as_of after reopen");
    assert_eq!(res_tx.len(), 1);
    assert_eq!(res_tx[0].edge.fact, "Alice works at Acme");
}

#[tokio::test]
async fn grafeo_core10_parity_suite() {
    use chrono::{TimeZone, Utc};
    use temporalgraph_core::{EpisodeInput, EpisodeSource, TemporalEngine};

    let guard = TempDirGuard::new("core10");
    let dir = guard.path();

    let driver = open_grafeo(dir.clone());
    run_core10_parity_suite(driver.clone()).await;

    // Verify updated entity/edge, deleted episode, and communities survive drop + reopen
    let group_id = format!("grafeo-core10-reopen-{}", Uuid::new_v4());
    let ep_del_id = Uuid::new_v4();
    let entity_id;
    let edge_id;
    {
        let llm = Arc::new(ContractMockLlm::new(driver.clone(), vec![group_id.clone()]));
        let engine = TemporalEngine::new(driver.clone(), llm);
        let res = engine
            .ingest_episode(EpisodeInput {
                uuid: Some(ep_del_id),
                tenant_id: None,
                group_id: group_id.clone(),
                name: "ep-reopen".to_string(),
                source: EpisodeSource::Message,
                source_description: "test".to_string(),
                content: "Alice | MANAGES | Bob | Alice manages Bob".to_string(),
                reference_time: Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap(),
            })
            .await
            .unwrap();
        assert_eq!(res.edges_created, 1);

        let alice = driver
            .find_entity_by_name(&group_id, "Alice")
            .await
            .unwrap()
            .unwrap();
        entity_id = alice.uuid;
        edge_id = driver.get_entity_edges(&group_id, entity_id).await.unwrap()[0].uuid;

        engine
            .update_entity(
                &group_id,
                entity_id,
                Some("Alice Reopened".to_string()),
                Some(vec!["Employee".to_string()]),
                Some("Updated summary".to_string()),
                None,
            )
            .await
            .unwrap();
        engine
            .update_entity_edge(
                &group_id,
                edge_id,
                None,
                Some("Alice Reopened manages Bob".to_string()),
                None,
            )
            .await
            .unwrap();
        engine
            .build_communities(std::slice::from_ref(&group_id))
            .await
            .unwrap();
        assert!(engine.delete_episode(&group_id, ep_del_id).await.unwrap());

        drop(engine);
        drop(driver);
    }

    let reopened = open_grafeo(dir);
    assert!(
        reopened
            .get_episode(&group_id, ep_del_id)
            .await
            .unwrap()
            .is_none()
    );
    let ent = reopened
        .get_entity(&group_id, entity_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(ent.name, "Alice Reopened");
    let edg = reopened
        .get_entity_edge(&group_id, edge_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(edg.fact, "Alice Reopened manages Bob");
    let comms = reopened.list_communities(&group_id, 10).await.unwrap();
    assert!(!comms.is_empty());
}
