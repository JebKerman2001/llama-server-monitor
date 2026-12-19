use std::time::{Duration, Instant};

use crate::{classify_model_tier, classify_model_tier_with_meta, LlamaServerConfig, MonitorState};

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
        classify_model_tier("kev-4b", 4.2, &["--tags".into(), "decision".into()]),
        "ollama_util"
    );
    assert_eq!(
        classify_model_tier_with_meta("kev-4b", 4.2, &[], &["decision".into()], &[]),
        "ollama_util"
    );
    assert_eq!(
        classify_model_tier_with_meta("custom-sys", 4.0, &[], &[], &["decisions".into()]),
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

    let decision_json = r#"{"data":[{"id":"kev-4b","tags":["decision"],"architecture":{"output_modalities":["decisions"]},"status":{"value":"loaded"},"meta":{"n_params":4207062528.0}}]}"#;
    let out6 = st.apply_poll(t0 + Duration::from_secs(21), Some(decision_json), |_| {
        Some((200, r#"[{"id":0,"is_processing":true}]"#.to_string()))
    });
    assert_eq!(
        out6.snapshot.get("llama:kev-4b:0").map(String::as_str),
        Some("ollama_util")
    );
}
