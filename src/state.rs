use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::classify::classify_model_tier_with_meta;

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

#[derive(Debug, Deserialize)]
struct ModelsResponse {
    #[serde(default)]
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    #[serde(default)]
    id: String,
    #[serde(default)]
    tags: Vec<String>,
    architecture: Option<ModelArchitecture>,
    status: Option<ModelStatus>,
    meta: Option<ModelMeta>,
}

#[derive(Debug, Deserialize)]
struct ModelArchitecture {
    #[serde(default)]
    output_modalities: Vec<String>,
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
                let output_modalities = entry
                    .architecture
                    .map(|a| a.output_modalities)
                    .unwrap_or_default();
                let tier = classify_model_tier_with_meta(
                    &model_id,
                    n_params_b,
                    &args,
                    &entry.tags,
                    &output_modalities,
                );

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
