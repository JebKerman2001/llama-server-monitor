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
