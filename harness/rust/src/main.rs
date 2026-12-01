use std::env;
use std::io::{self, Read, Write};
use std::process;

use exynova_guard::{
    check_workspace_path_safe, compute_tool_call_fingerprint, evaluate_permission, json_quote,
    redact_secrets, search_matches_to_json, search_workspace, version_json,
};

const DEFAULT_MAX_SEARCH_RESULTS: usize = 200;

fn parse_bool(raw: &str) -> Result<bool, String> {
    match raw {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => Err(format!("expected boolean 'true' or 'false', got '{}'", raw)),
    }
}

fn print_usage() {
    eprintln!(
        "Usage:\n  \
         exynova-guard version\n  \
         exynova-guard check-path <workspace_root> <candidate_path>\n  \
         exynova-guard redact\n  \
         exynova-guard fingerprint <tool_name> <json_args>\n  \
         exynova-guard permission <autonomy_mode> <permission_tier> <inside_sandbox:true|false> [requires_confirmation_in_hybrid:true|false]\n  \
         exynova-guard search <workspace_root> <pattern> [--max-results N]"
    );
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let subcmd = args.get(1).map(String::as_str).unwrap_or("");

    match subcmd {
        "version" => {
            if args.len() != 2 {
                return Err("version takes no arguments".to_string());
            }
            println!("{}", version_json());
            Ok(())
        }
        "check-path" => {
            if args.len() != 4 {
                return Err("usage: check-path <workspace_root> <candidate_path>".to_string());
            }
            let result = check_workspace_path_safe(&args[2], &args[3]);
            println!("{}", result.to_json());
            Ok(())
        }
        "redact" => {
            if args.len() != 2 {
                return Err("redact takes no positional arguments (reads stdin)".to_string());
            }
            let mut buf = Vec::new();
            io::stdin()
                .read_to_end(&mut buf)
                .map_err(|e| format!("failed to read stdin: {}", e))?;
            let input = String::from_utf8_lossy(&buf);
            let redacted = redact_secrets(&input);
            let mut stdout = io::stdout().lock();
            stdout
                .write_all(redacted.as_bytes())
                .map_err(|e| format!("failed to write stdout: {}", e))?;
            stdout
                .flush()
                .map_err(|e| format!("failed to flush stdout: {}", e))?;
            Ok(())
        }
        "fingerprint" => {
            if args.len() != 4 {
                return Err("usage: fingerprint <tool_name> <json_args>".to_string());
            }
            let fp = compute_tool_call_fingerprint(&args[2], &args[3])?;
            println!("{{\"fingerprint\":{}}}", json_quote(&fp));
            Ok(())
        }
        "permission" => {
            if args.len() < 5 || args.len() > 6 {
                return Err(
                    "usage: permission <autonomy_mode> <permission_tier> <inside_sandbox:true|false> [requires_confirmation_in_hybrid:true|false]"
                        .to_string(),
                );
            }
            let inside_sandbox = parse_bool(&args[4])?;
            let req_confirm = if args.len() == 6 {
                parse_bool(&args[5])?
            } else {
                true
            };
            let decision = evaluate_permission(&args[2], &args[3], inside_sandbox, req_confirm);
            println!("{}", decision.to_json());
            Ok(())
        }
        "search" => {
            if args.len() < 4 {
                return Err(
                    "usage: search <workspace_root> <pattern> [--max-results N]".to_string()
                );
            }
            let workspace_root = &args[2];
            let pattern = &args[3];
            let mut max_results = DEFAULT_MAX_SEARCH_RESULTS;

            let mut idx = 4;
            while idx < args.len() {
                if args[idx] == "--max-results" {
                    let val = args
                        .get(idx + 1)
                        .ok_or_else(|| "--max-results requires a numeric value".to_string())?;
                    max_results = val
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --max-results value '{}'", val))?;
                    idx += 2;
                } else {
                    return Err(format!("unexpected argument '{}'", args[idx]));
                }
            }

            let matches = search_workspace(workspace_root, pattern, max_results)?;
            println!("{}", search_matches_to_json(&matches));
            Ok(())
        }
        "" | "-h" | "--help" | "help" => {
            print_usage();
            if subcmd.is_empty() {
                process::exit(2);
            }
            Ok(())
        }
        other => Err(format!("unknown subcommand '{}'", other)),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {}", err);
        print_usage();
        process::exit(2);
    }
}
