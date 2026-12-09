use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use llama_server_monitor::{poll_once_http, LlamaServerConfig, MonitorState};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut url = std::env::var("LLAMA_SERVER_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
    let mut watch = false;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--url" => {
                i += 1;
                if i < args.len() {
                    url = args[i].clone();
                }
            }
            "--watch" => watch = true,
            "--once" => watch = false,
            "--json" => json_out = true,
            "-h" | "--help" => {
                println!("Usage: llama-server-monitor [--url URL] [--once | --watch] [--json]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let mut state = MonitorState::new(
        LlamaServerConfig {
            url,
            ..Default::default()
        },
        15,
    );
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_millis(300))
        .build();

    if watch {
        let mut last = None;
        loop {
            let out = poll_once_http(&mut state, &agent, Instant::now());
            let cur = (out.reachable, out.snapshot.clone());
            if last.as_ref() != Some(&cur) {
                if json_out {
                    println!(
                        "{}",
                        serde_json::json!({"reachable": out.reachable, "slots": out.snapshot})
                    );
                } else {
                    println!("reachable={} slots={:?}", out.reachable, out.snapshot);
                }
                last = Some(cur);
            }
            thread::sleep(Duration::from_millis((out.wait_sec.max(0.05) * 1000.0) as u64));
        }
    }

    let out = poll_once_http(&mut state, &agent, Instant::now());
    if json_out {
        println!(
            "{}",
            serde_json::json!({"reachable": out.reachable, "slots": out.snapshot})
        );
    } else {
        println!("reachable={} slots={:?}", out.reachable, out.snapshot);
    }
    if out.reachable {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
