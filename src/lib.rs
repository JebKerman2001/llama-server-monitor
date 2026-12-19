mod classify;
mod state;
#[cfg(test)]
mod tests;

pub use classify::{
    classify_model_tier, classify_model_tier_with_meta, has_decision_flag, has_embed_or_rerank,
    has_ngl_zero, is_decision_model,
};
pub use state::{poll_once_http, LlamaServerConfig, MonitorState, PollOutcome};

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub struct LlamaServerMonitor {
    state: Arc<Mutex<MonitorState>>,
    snapshot: Arc<Mutex<(bool, BTreeMap<String, String>)>>,
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl LlamaServerMonitor {
    pub fn new(cfg: LlamaServerConfig, notification_timeout_sec: u64) -> Self {
        Self {
            state: Arc::new(Mutex::new(MonitorState::new(cfg, notification_timeout_sec))),
            snapshot: Arc::new(Mutex::new((false, BTreeMap::new()))),
            stop_flag: Arc::new(AtomicBool::new(false)),
            handle: None,
        }
    }

    pub fn start(&mut self) {
        if self.handle.is_some() {
            return;
        }
        let state = Arc::clone(&self.state);
        let snapshot = Arc::clone(&self.snapshot);
        let stop_flag = Arc::clone(&self.stop_flag);
        self.handle = Some(thread::spawn(move || {
            let agent = ureq::AgentBuilder::new()
                .timeout(Duration::from_millis(300))
                .build();
            while !stop_flag.load(Ordering::Relaxed) {
                let outcome = {
                    let mut guard = state.lock().unwrap();
                    poll_once_http(&mut guard, &agent, Instant::now())
                };
                {
                    let mut snap = snapshot.lock().unwrap();
                    *snap = (outcome.reachable, outcome.snapshot);
                }
                let total_ms = (outcome.wait_sec.max(0.05) * 1000.0) as u64;
                let mut slept = 0u64;
                while slept < total_ms && !stop_flag.load(Ordering::Relaxed) {
                    let chunk = (total_ms - slept).min(50);
                    thread::sleep(Duration::from_millis(chunk));
                    slept += chunk;
                }
            }
        }));
    }

    pub fn update_config(&self, cfg: LlamaServerConfig, notification_timeout_sec: u64) {
        if let Ok(mut guard) = self.state.lock() {
            guard.update_config(cfg, notification_timeout_sec);
        }
    }

    pub fn get_snapshot(&self) -> (bool, BTreeMap<String, String>) {
        self.snapshot.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for LlamaServerMonitor {
    fn drop(&mut self) {
        self.stop();
    }
}
