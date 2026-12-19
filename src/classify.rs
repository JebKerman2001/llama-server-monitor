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

pub fn has_decision_flag(args: &[String]) -> bool {
    let is_decision_val = |val: &str| {
        val.split(',').any(|tok| {
            matches!(tok.trim().to_ascii_lowercase().as_str(), "decision" | "systemone")
        })
    };
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].trim();
        if arg == "--tags" && i + 1 < args.len() {
            if is_decision_val(&args[i + 1]) {
                return true;
            }
            i += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--tags=") {
            if is_decision_val(val) {
                return true;
            }
        }
        i += 1;
    }
    false
}

pub fn is_decision_model(tags: &[String], output_modalities: &[String], args: &[String]) -> bool {
    let tag_match = tags.iter().any(|t| {
        matches!(t.trim().to_ascii_lowercase().as_str(), "decision" | "systemone")
    });
    let mod_match = output_modalities.iter().any(|m| {
        matches!(m.trim().to_ascii_lowercase().as_str(), "decisions" | "decision")
    });
    tag_match || mod_match || has_decision_flag(args)
}

pub fn classify_model_tier(model_id: &str, n_params_b: f64, args: &[String]) -> &'static str {
    let lower_id = model_id.to_ascii_lowercase();
    if has_embed_or_rerank(args)
        || has_decision_flag(args)
        || lower_id.contains("embed")
        || lower_id.contains("rerank")
    {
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

pub fn classify_model_tier_with_meta(
    model_id: &str,
    n_params_b: f64,
    args: &[String],
    tags: &[String],
    output_modalities: &[String],
) -> &'static str {
    if is_decision_model(tags, output_modalities, args) {
        return "ollama_util";
    }
    classify_model_tier(model_id, n_params_b, args)
}
