#![cfg(feature = "integration")]

use std::path::PathBuf;
use std::sync::Arc;

use temporalgraph_core::GraphDriver;
use temporalgraph_core::test_support::{
    run_capability_honesty_suite, run_concurrency_contract_suite, run_differential_parity_suite,
    run_driver_contract_suite, run_edge_case_contract_suite, run_graphiti_feature_suite,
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
