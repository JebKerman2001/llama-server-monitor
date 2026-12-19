use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Deserialize;

#[derive(Debug, Clone)]
pub struct LlamaServerConfig {
    pub enabled: bool,
    pub url: String,
    pub poll_active_sec: f64,
    pub poll_loaded_sec: f64,
    pub poll_idle_sec: f64,
    pub poll_unreachable_sec: f64,
}

impl Default for LlamaServerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            url: "http://127.0.0.1:8080".to_string(),
            poll_active_sec: 0.25,
            poll_loaded_sec: 0.5,
            poll_idle_sec: 1.5,
            poll_unreachable_sec: 5.0,
        }
    }
}

pub fn has_ngl_zero(args: &[String]) -> bool {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].trim();
        if (arg == "-ngl" || arg == "--n-gpu-layers") && i + 1 < args.len() {
            if args[i + 1].trim() == "0" {
                return true;
            }
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--n-gpu-layers=") {
            if val.trim() == "0" {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn parse_param_billions_from_id(model_id: &str) -> Option<f64> {
    let lower = model_id.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b != b'b' {
            continue;
        }
        let after_ok = idx + 1 == bytes.len() || matches!(bytes[idx + 1], b':' | b'-' | b'_');
        if !after_ok || idx == 0 {
            continue;
        }
        let mut start = idx;
        while start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
            start -= 1;
        }
        if start == idx {
            continue;
        }
        let before_ok = start == 0 || matches!(bytes[start - 1], b':' | b'-' | b'_');
        if !before_ok {
            continue;
        }
        if let Ok(val) = lower[start..idx].parse::<f64>() {
            return Some(val);
        }
    }
    None
}

pub fn has_embed_or_rerank(args: &[String]) -> bool {
    args.iter().any(|arg| {
        matches!(
            arg.trim(),
            "--embedding" | "--embeddings" | "--rerank" | "--reranking"
        )
    })
}

pub fn classify_model_tier(model_id: &str, n_params_b: f64, args: &[String]) -> &'static str {
    let lower_id = model_id.to_ascii_lowercase();
    if has_embed_or_rerank(args) || lower_id.contains("embed") || lower_id.contains("rerank") {
        return "ollama_util";
    }
    if has_ngl_zero(args) {
        return "ollama_ram";
    }
    if n_params_b >= 20.0 {
        return "ollama_heavy";
    }
    if n_params_b > 0.0 {
        return "ollama_fast";
    }
    if let Some(b) = parse_param_billions_from_id(model_id) {
        if b >= 20.0 {
            return "ollama_heavy";
        }
    }
    "ollama_fast"
}

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    #[serde(default)]
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    #[serde(default)]
    id: String,
    status: Option<ModelStatus>,
    meta: Option<ModelMeta>,
}

#[derive(Debug, Deserialize)]
struct ModelStatus {
    #[serde(default)]
    value: String,
    #[serde(default)]
    args: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ModelMeta {
    n_params: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct SlotEntry {
    id: Option<serde_json::Value>,
    #[serde(default)]
    is_processing: bool,
}

#[derive(Debug, Clone)]
pub struct PollOutcome {
    pub wait_sec: f64,
    pub reachable: bool,
    pub snapshot: BTreeMap<String, String>,
}

pub struct MonitorState {
    cfg: LlamaServerConfig,
    notification_timeout_sec: u64,
    active_slots: HashMap<String, String>,
    done_slots: HashMap<String, Instant>,
}

impl MonitorState {
    pub fn new(cfg: LlamaServerConfig, notification_timeout_sec: u64) -> Self {
        Self {
            cfg,
            notification_timeout_sec,
            active_slots: HashMap::new(),
            done_slots: HashMap::new(),
        }
    }

    pub fn update_config(&mut self, cfg: LlamaServerConfig, notification_timeout_sec: u64) {
        self.cfg = cfg;
        self.notification_timeout_sec = notification_timeout_sec;
    }

    pub fn server_url(&self) -> String {
        let raw = self.cfg.url.trim().trim_end_matches('/');
        if raw.contains("://") {
            raw.to_string()
        } else {
            format!("http://{raw}")
        }
    }

    pub fn select_poll_interval(&self, reachable: bool, has_loaded: bool) -> f64 {
        if !reachable {
            return self.cfg.poll_unreachable_sec;
        }
        if !self.active_slots.is_empty() || !self.done_slots.is_empty() {
            return self.cfg.poll_active_sec;
        }
        if has_loaded {
            return self.cfg.poll_loaded_sec;
        }
        self.cfg.poll_idle_sec
    }

    pub fn apply_poll<F>(&mut self, now: Instant, models_json: Option<&str>, mut fetch_slots: F) -> PollOutcome
    where
        F: FnMut(&str) -> Option<(u16, String)>,
    {
        let mut reachable = false;
        let mut models = Vec::new();
        if let Some(body) = models_json {
            if let Ok(parsed) = serde_json::from_str::<ModelsResponse>(body) {
                reachable = true;
                models = parsed.data;
            }
        }

        let mut loaded_models: Vec<(String, &'static str)> = Vec::new();
        if reachable {
            let mut active_model_ids = HashSet::new();
            for entry in models {
                let model_id = entry.id.trim().to_string();
                if model_id.is_empty() {
                    continue;
                }
                let (status_val, args) = match entry.status {
                    Some(st) => (st.value.trim().to_ascii_lowercase(), st.args),
                    None => (String::new(), Vec::new()),
                };
                let n_params_b = entry.meta.and_then(|m| m.n_params).unwrap_or(0.0) / 1e9;
                let tier = classify_model_tier(&model_id, n_params_b, &args);

                if status_val == "loading" {
                    active_model_ids.insert(model_id.clone());
                    let load_key = format!("llama:{model_id}:0");
                    self.active_slots.insert(load_key.clone(), tier.to_string());
                    self.done_slots.remove(&load_key);
                } else if status_val == "loaded" {
                    active_model_ids.insert(model_id.clone());
                    loaded_models.push((model_id, tier));
                }
            }

            let disappeared: Vec<String> = self
                .active_slots
                .keys()
                .filter(|k| {
                    let mut parts = k.splitn(3, ':');
                    match (parts.next(), parts.next()) {
                        (Some("llama"), Some(mid)) => !active_model_ids.contains(mid),
                        _ => false,
                    }
                })
                .cloned()
                .collect();
            for key in disappeared {
                self.active_slots.remove(&key);
                self.done_slots.insert(key, now);
            }

            for (model_id, tier) in &loaded_models {
                if let Some((status, body)) = fetch_slots(model_id) {
                    if status == 503 {
                        let load_key = format!("llama:{model_id}:0");
                        self.active_slots.insert(load_key.clone(), (*tier).to_string());
                        self.done_slots.remove(&load_key);
                        continue;
                    }
                    if status == 200 {
                        if let Ok(slots) = serde_json::from_str::<Vec<SlotEntry>>(&body) {
                            for slot in slots {
                                let Some(slot_id) = slot.id else {
                                    continue;
                                };
                                let slot_id_str = match slot_id {
                                    serde_json::Value::Number(n) => n.to_string(),
                                    serde_json::Value::String(s) => s,
                                    other => other.to_string(),
                                };
                                let slot_key = format!("llama:{model_id}:{slot_id_str}");
                                if slot.is_processing {
                                    self.active_slots.insert(slot_key.clone(), (*tier).to_string());
                                    self.done_slots.remove(&slot_key);
                                } else if self.active_slots.remove(&slot_key).is_some() {
                                    self.done_slots.insert(slot_key, now);
                                }
                            }
                        }
                    }
                }
            }
        }

        let timeout = Duration::from_secs(self.notification_timeout_sec);
        self.done_slots.retain(|_, ts| now.saturating_duration_since(*ts) <= timeout);

        let mut snapshot = BTreeMap::new();
        for k in self.done_slots.keys() {
            snapshot.insert(k.clone(), "local_done".to_string());
        }
        for (k, v) in &self.active_slots {
            snapshot.insert(k.clone(), v.clone());
        }

        let wait_sec = self.select_poll_interval(reachable, !loaded_models.is_empty());
        PollOutcome {
            wait_sec,
            reachable,
            snapshot,
        }
    }
}

pub fn poll_once_http(state: &mut MonitorState, agent: &ureq::Agent, now: Instant) -> PollOutcome {
    let base_url = state.server_url();
    let models_json = agent
        .get(&format!("{base_url}/v1/models"))
        .timeout(Duration::from_millis(250))
        .call()
        .ok()
        .and_then(|r| if r.status() == 200 { r.into_string().ok() } else { None });

    state.apply_poll(now, models_json.as_deref(), |model_id| {
        let resp = agent
            .get(&format!("{base_url}/slots"))
            .query("model", model_id)
            .timeout(Duration::from_millis(250))
            .call();
        match resp {
            Ok(r) => {
                let code = r.status();
                let body = r.into_string().unwrap_or_default();
                Some((code, body))
            }
            Err(ureq::Error::Status(code, r)) => Some((code, r.into_string().unwrap_or_default())),
            Err(_) => None,
        }
    })
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_model_tiers() {
        assert_eq!(
            classify_model_tier("embed-gemma", 0.0, &["--embeddings".into()]),
            "ollama_util"
        );
        assert_eq!(
            classify_model_tier("rerank-bge", 0.0, &["--reranking".into()]),
            "ollama_util"
        );
        assert_eq!(
            classify_model_tier("embed-custom", 0.3, &["-ngl".into(), "0".into()]),
            "ollama_util"
        );
        assert_eq!(
            classify_model_tier("qwen3.5-9b", 9.0, &["-ngl".into(), "0".into()]),
            "ollama_ram"
        );
        assert_eq!(
            classify_model_tier("qwen3.5-9b", 9.0, &["--n-gpu-layers=0".into()]),
            "ollama_ram"
        );
        assert_eq!(classify_model_tier("qwen3.8-27b", 27.0, &[]), "ollama_heavy");
        assert_eq!(classify_model_tier("gemma4-12b", 12.0, &[]), "ollama_fast");
        assert_eq!(classify_model_tier("custom-32b", 0.0, &[]), "ollama_heavy");
    }

    #[test]
    fn adaptive_polling_and_slot_lifecycle() {
        let mut st = MonitorState::new(LlamaServerConfig::default(), 15);
        let t0 = Instant::now();

        let out1 = st.apply_poll(t0, None, |_| None);
        assert!(!out1.reachable);
        assert_eq!(out1.wait_sec, 5.0);

        let idle_json = r#"{"data":[{"id":"qwen3.5-4b","status":{"value":"unloaded"}}]}"#;
        let out2 = st.apply_poll(t0 + Duration::from_secs(1), Some(idle_json), |_| None);
        assert!(out2.reachable);
        assert_eq!(out2.wait_sec, 1.5);

        let loaded_json = r#"{"data":[{"id":"qwen3.8-27b","status":{"value":"loaded"},"meta":{"n_params":27000000000.0}}]}"#;
        let out3 = st.apply_poll(t0 + Duration::from_secs(2), Some(loaded_json), |_| {
            Some((200, r#"[{"id":0,"is_processing":true}]"#.to_string()))
        });
        assert_eq!(out3.wait_sec, 0.25);
        assert_eq!(
            out3.snapshot.get("llama:qwen3.8-27b:0").map(String::as_str),
            Some("ollama_heavy")
        );

        let out4 = st.apply_poll(t0 + Duration::from_secs(3), Some(loaded_json), |_| {
            Some((200, r#"[{"id":0,"is_processing":false}]"#.to_string()))
        });
        assert_eq!(
            out4.snapshot.get("llama:qwen3.8-27b:0").map(String::as_str),
            Some("local_done")
        );

        let out5 = st.apply_poll(t0 + Duration::from_secs(20), Some(loaded_json), |_| {
            Some((200, r#"[{"id":0,"is_processing":false}]"#.to_string()))
        });
        assert_eq!(out5.wait_sec, 0.5);
        assert!(out5.snapshot.is_empty());
    }
}
