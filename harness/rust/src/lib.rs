//! ExyNova native security guards and workspace search library.
//!
//! Zero-dependency (stdlib-only) implementation mirroring `contracts/v1/contract_validator.py`.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

pub const PKG_NAME: &str = "exynova-guard";
pub const PKG_VERSION: &str = "0.1.0";

pub const ALLOWED_AUTONOMY_MODES: &[&str] = &["manual", "hybrid", "autonomous"];
pub const ALLOWED_PERMISSION_TIERS: &[&str] = &[
    "read_only",
    "workspace_write",
    "terminal_exec",
    "network_read",
    "network_mutating",
    "device_ui",
    "destructive",
];

const SKIP_SEARCH_DIRS: &[&str] = &[
    ".git",
    "build-host",
    "build-android",
    "local_artifacts",
    "target",
];

const BINARY_PROBE_BYTES: usize = 8192;
const MAX_SYMLINK_DEPTH: usize = 40;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathCheckResult {
    pub safe: bool,
    pub reason: String,
}

impl PathCheckResult {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"safe\":{},\"reason\":{}}}",
            self.safe,
            json_quote(&self.reason)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PermissionDecision {
    pub decision: String,
    pub reason: String,
}

impl PermissionDecision {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"decision\":{},\"reason\":{}}}",
            json_quote(&self.decision),
            json_quote(&self.reason)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchMatch {
    pub file: String,
    pub line: usize,
    pub text: String,
}

impl SearchMatch {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"file\":{},\"line\":{},\"text\":{}}}",
            json_quote(&self.file),
            self.line,
            json_quote(&self.text)
        )
    }
}

pub fn version_json() -> String {
    format!(
        "{{\"name\":{},\"version\":{}}}",
        json_quote(PKG_NAME),
        json_quote(PKG_VERSION)
    )
}

/// Escape a string as a JSON string literal (`ensure_ascii=False` semantics).
pub fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ---------------------------------------------------------------------------
// Workspace path safety guard
// ---------------------------------------------------------------------------

fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    if !cfg!(windows) {
        return path.to_path_buf();
    }
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{}", rest));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        let bytes = rest.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

fn extract_drive_letter(raw: &str) -> Option<u8> {
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        Some(bytes[0].to_ascii_lowercase())
    } else {
        None
    }
}

fn is_drive_relative_windows(raw: &str) -> bool {
    if !cfg!(windows) {
        return false;
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        !matches!(bytes.get(2), Some(b'\\') | Some(b'/'))
    } else {
        false
    }
}

fn lexically_normalize(path: &Path) -> PathBuf {
    let mut prefix: Option<std::ffi::OsString> = None;
    let mut has_root = false;
    let mut parts: Vec<std::ffi::OsString> = Vec::new();

    for comp in path.components() {
        match comp {
            Component::Prefix(p) => {
                prefix = Some(p.as_os_str().to_os_string());
            }
            Component::RootDir => {
                has_root = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if !parts.is_empty() {
                    parts.pop();
                }
            }
            Component::Normal(seg) => {
                parts.push(seg.to_os_string());
            }
        }
    }

    let mut out = PathBuf::new();
    if let Some(p) = prefix {
        out.push(p);
    }
    if has_root {
        out.push(std::path::MAIN_SEPARATOR.to_string());
    }
    for part in parts {
        out.push(part);
    }
    out
}

/// Canonicalize an existing path or resolve the deepest existing ancestor + broken symlinks.
fn resolve_real_path(abs_path: &Path, depth: usize) -> PathBuf {
    if depth > MAX_SYMLINK_DEPTH {
        return lexically_normalize(abs_path);
    }

    if let Ok(canon) = fs::canonicalize(abs_path) {
        return strip_windows_verbatim_prefix(&canon);
    }

    let normalized = lexically_normalize(abs_path);
    if let Ok(canon) = fs::canonicalize(&normalized) {
        return strip_windows_verbatim_prefix(&canon);
    }

    // Walk components incrementally from prefix/root so any intermediate symlink
    // (including broken symlinks) is resolved before evaluating subsequent `..`.
    let mut current = PathBuf::new();
    let comps: Vec<Component<'_>> = abs_path.components().collect();

    for (idx, comp) in comps.iter().enumerate() {
        match comp {
            Component::Prefix(p) => current.push(p.as_os_str()),
            Component::RootDir => current.push(std::path::MAIN_SEPARATOR.to_string()),
            Component::CurDir => {}
            Component::ParentDir => {
                current.pop();
            }
            Component::Normal(seg) => {
                current.push(seg);
                if let Ok(canon) = fs::canonicalize(&current) {
                    current = strip_windows_verbatim_prefix(&canon);
                } else if let Ok(meta) = fs::symlink_metadata(&current) {
                    if meta.file_type().is_symlink() {
                        if let Ok(target) = fs::read_link(&current) {
                            let target_clean = strip_windows_verbatim_prefix(&target);
                            let base = current.parent().unwrap_or_else(|| Path::new(""));
                            let mut next = if target_clean.is_absolute() {
                                target_clean
                            } else {
                                base.join(target_clean)
                            };
                            for rem in &comps[idx + 1..] {
                                next.push(rem.as_os_str());
                            }
                            return resolve_real_path(&next, depth + 1);
                        }
                    }
                }
            }
        }
    }

    if let Ok(canon) = fs::canonicalize(&current) {
        strip_windows_verbatim_prefix(&canon)
    } else {
        lexically_normalize(&current)
    }
}

fn make_absolute(base_dir: Option<&Path>, raw: &Path) -> PathBuf {
    if raw.is_absolute() {
        raw.to_path_buf()
    } else if let Some(base) = base_dir {
        base.join(raw)
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(raw)
    } else {
        raw.to_path_buf()
    }
}

fn path_components_normalized(path: &Path) -> (Option<String>, bool, Vec<String>) {
    let mut prefix = None;
    let mut has_root = false;
    let mut parts = Vec::new();

    for comp in path.components() {
        match comp {
            Component::Prefix(p) => {
                let s = p.as_os_str().to_string_lossy();
                prefix = Some(if cfg!(windows) {
                    s.to_lowercase()
                } else {
                    s.into_owned()
                });
            }
            Component::RootDir => has_root = true,
            Component::CurDir => {}
            Component::ParentDir => {
                parts.pop();
            }
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                parts.push(if cfg!(windows) {
                    s.to_lowercase()
                } else {
                    s.into_owned()
                });
            }
        }
    }
    (prefix, has_root, parts)
}

/// Ensure `candidate_path` resolves inside `workspace_root` without traversal,
/// prefix collision, drive escape, UNC escape, or symlink escape.
pub fn check_workspace_path_safe(workspace_root: &str, candidate_path: &str) -> PathCheckResult {
    if workspace_root.trim().is_empty() || candidate_path.trim().is_empty() {
        return PathCheckResult {
            safe: false,
            reason: "empty_path".to_string(),
        };
    }
    if workspace_root.contains('\0') || candidate_path.contains('\0') {
        return PathCheckResult {
            safe: false,
            reason: "nul_byte_in_path".to_string(),
        };
    }
    if candidate_path.starts_with(r"\\") || candidate_path.starts_with("//") {
        return PathCheckResult {
            safe: false,
            reason: "unc_or_device_path_blocked".to_string(),
        };
    }
    if is_drive_relative_windows(candidate_path) {
        return PathCheckResult {
            safe: false,
            reason: "drive_escape_blocked".to_string(),
        };
    }

    let root_abs = make_absolute(None, Path::new(workspace_root));
    let root_real = resolve_real_path(&root_abs, 0);

    if cfg!(windows) {
        let root_str = root_real.to_string_lossy();
        if let (Some(rd), Some(cd)) = (
            extract_drive_letter(&root_str),
            extract_drive_letter(candidate_path),
        ) {
            if rd != cd {
                return PathCheckResult {
                    safe: false,
                    reason: "drive_escape_blocked".to_string(),
                };
            }
        }
    }

    let candidate_abs = make_absolute(Some(&root_real), Path::new(candidate_path));
    let candidate_real = resolve_real_path(&candidate_abs, 0);

    let (root_prefix, root_has_root, root_parts) = path_components_normalized(&root_real);
    let (cand_prefix, cand_has_root, cand_parts) = path_components_normalized(&candidate_real);

    if root_prefix != cand_prefix {
        return PathCheckResult {
            safe: false,
            reason: "drive_escape_blocked".to_string(),
        };
    }
    if root_has_root != cand_has_root {
        return PathCheckResult {
            safe: false,
            reason: "workspace_escape_blocked".to_string(),
        };
    }
    if cand_parts.len() < root_parts.len() || cand_parts[..root_parts.len()] != root_parts[..] {
        return PathCheckResult {
            safe: false,
            reason: "workspace_escape_blocked".to_string(),
        };
    }

    PathCheckResult {
        safe: true,
        reason: candidate_real.to_string_lossy().into_owned(),
    }
}

// ---------------------------------------------------------------------------
// Secret redaction (byte/slice scanner, zero regex dependency)
// ---------------------------------------------------------------------------

struct PrefixRule {
    prefix: &'static [u8],
    min_tail: usize,
    allow_dash: bool,
    allow_underscore: bool,
    replacement: &'static str,
}

const PREFIX_RULES: &[PrefixRule] = &[
    PrefixRule {
        prefix: b"sk-or-v1-",
        min_tail: 12,
        allow_dash: true,
        allow_underscore: true,
        replacement: "[REDACTED_OPENROUTER_KEY]",
    },
    PrefixRule {
        prefix: b"sk-ant-",
        min_tail: 12,
        allow_dash: true,
        allow_underscore: true,
        replacement: "[REDACTED_ANTHROPIC_KEY]",
    },
    PrefixRule {
        prefix: b"sk-",
        min_tail: 16,
        allow_dash: true,
        allow_underscore: true,
        replacement: "[REDACTED_API_KEY]",
    },
    PrefixRule {
        prefix: b"nvapi-",
        min_tail: 16,
        allow_dash: true,
        allow_underscore: true,
        replacement: "[REDACTED_NVIDIA_KEY]",
    },
    PrefixRule {
        prefix: b"AIza",
        min_tail: 20,
        allow_dash: true,
        allow_underscore: true,
        replacement: "[REDACTED_GOOGLE_KEY]",
    },
    PrefixRule {
        prefix: b"hf_",
        min_tail: 16,
        allow_dash: false,
        allow_underscore: false,
        replacement: "[REDACTED_HF_TOKEN]",
    },
    PrefixRule {
        prefix: b"ghp_",
        min_tail: 16,
        allow_dash: false,
        allow_underscore: false,
        replacement: "[REDACTED_GH_TOKEN]",
    },
    PrefixRule {
        prefix: b"gho_",
        min_tail: 16,
        allow_dash: false,
        allow_underscore: false,
        replacement: "[REDACTED_GH_TOKEN]",
    },
    PrefixRule {
        prefix: b"ghu_",
        min_tail: 16,
        allow_dash: false,
        allow_underscore: false,
        replacement: "[REDACTED_GH_TOKEN]",
    },
    PrefixRule {
        prefix: b"ghs_",
        min_tail: 16,
        allow_dash: false,
        allow_underscore: false,
        replacement: "[REDACTED_GH_TOKEN]",
    },
    PrefixRule {
        prefix: b"github_pat_",
        min_tail: 20,
        allow_dash: false,
        allow_underscore: true,
        replacement: "[REDACTED_GH_PAT]",
    },
];

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn starts_at_word_boundary(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || !is_word_byte(bytes[idx - 1])
}

/// Trim match end backwards if needed so `\b` holds at the end of the token.
fn adjust_end_for_word_boundary(bytes: &[u8], min_end: usize, mut end: usize) -> Option<usize> {
    while end >= min_end {
        let last_is_word = end > 0 && is_word_byte(bytes[end - 1]);
        let next_is_non_word = end == bytes.len() || !is_word_byte(bytes[end]);
        if last_is_word && next_is_non_word {
            return Some(end);
        }
        if end == min_end {
            break;
        }
        end -= 1;
    }
    None
}

fn apply_prefix_rule(input: &str, rule: &PrefixRule) -> String {
    let bytes = input.as_bytes();
    let plen = rule.prefix.len();
    if bytes.len() < plen + rule.min_tail {
        return input.to_string();
    }

    let mut out = String::with_capacity(input.len());
    let mut last_copied = 0usize;
    let mut i = 0usize;

    while i + plen + rule.min_tail <= bytes.len() {
        if starts_at_word_boundary(bytes, i) && &bytes[i..i + plen] == rule.prefix {
            let tail_start = i + plen;
            let mut end = tail_start;
            while end < bytes.len() {
                let b = bytes[end];
                let ok = b.is_ascii_alphanumeric()
                    || (rule.allow_dash && b == b'-')
                    || (rule.allow_underscore && b == b'_');
                if !ok {
                    break;
                }
                end += 1;
            }

            let min_end = tail_start + rule.min_tail;
            if end >= min_end {
                if let Some(matched_end) = adjust_end_for_word_boundary(bytes, min_end, end) {
                    out.push_str(&input[last_copied..i]);
                    out.push_str(rule.replacement);
                    last_copied = matched_end;
                    i = matched_end;
                    continue;
                }
            }
        }
        i += 1;
    }

    if last_copied == 0 {
        return input.to_string();
    }
    out.push_str(&input[last_copied..]);
    out
}

fn apply_bearer_rule(input: &str) -> String {
    let bytes = input.as_bytes();
    const BEARER: &[u8] = b"bearer";
    const MIN_TAIL: usize = 12;

    if bytes.len() < BEARER.len() + 1 + MIN_TAIL {
        return input.to_string();
    }

    let mut out = String::with_capacity(input.len());
    let mut last_copied = 0usize;
    let mut i = 0usize;

    while i + BEARER.len() + 1 + MIN_TAIL <= bytes.len() {
        if starts_at_word_boundary(bytes, i)
            && bytes[i..i + BEARER.len()].eq_ignore_ascii_case(BEARER)
        {
            let mut ws = i + BEARER.len();
            while ws < bytes.len() && bytes[ws].is_ascii_whitespace() {
                ws += 1;
            }
            if ws > i + BEARER.len() && ws + MIN_TAIL <= bytes.len() {
                let mut end = ws;
                while end < bytes.len() {
                    let b = bytes[end];
                    if b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-' {
                        end += 1;
                    } else {
                        break;
                    }
                }
                let min_end = ws + MIN_TAIL;
                if end >= min_end {
                    if let Some(matched_end) = adjust_end_for_word_boundary(bytes, min_end, end) {
                        out.push_str(&input[last_copied..i]);
                        out.push_str("Bearer [REDACTED_TOKEN]");
                        last_copied = matched_end;
                        i = matched_end;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    if last_copied == 0 {
        return input.to_string();
    }
    out.push_str(&input[last_copied..]);
    out
}

/// Redact known API key formats and bearer tokens from text.
pub fn redact_secrets(text: &str) -> String {
    let mut redacted = text.to_string();
    for rule in PREFIX_RULES {
        redacted = apply_prefix_rule(&redacted, rule);
    }
    apply_bearer_rule(&redacted)
}

// ---------------------------------------------------------------------------
// Minimal JSON parser + canonicalizer (sorted keys, compact separators)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn write_canonical(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Int(n) => out.push_str(&n.to_string()),
            JsonValue::UInt(n) => out.push_str(&n.to_string()),
            JsonValue::Float(f) => {
                if *f == 0.0 && f.is_sign_negative() {
                    out.push_str("-0.0");
                } else {
                    let s = f.to_string();
                    out.push_str(&s);
                    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                        out.push_str(".0");
                    }
                }
            }
            JsonValue::Str(s) => out.push_str(&json_quote(s)),
            JsonValue::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_canonical(out);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    out.push_str(&json_quote(k));
                    out.push(':');
                    v.write_canonical(out);
                }
                out.push('}');
            }
        }
    }
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn parse_all(&mut self) -> Result<JsonValue, String> {
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.src.len() {
            return Err(format!("trailing JSON bytes at offset {}", self.pos));
        }
        Ok(val)
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(format!(
                "unexpected byte '{}' at offset {}",
                b as char, self.pos
            )),
            None => Err("unexpected end of JSON input".to_string()),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.src.len() {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let hex = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
            .map_err(|_| "invalid UTF-8 in \\uXXXX escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(hex, 16).map_err(|_| format!("invalid hex escape '\\u{}'", hex))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.src.get(self.pos) != Some(&b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();

        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .src
                    .get(self.pos)
                    .ok_or_else(|| "unterminated JSON escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.src.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("missing low surrogate in JSON string".to_string());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid low surrogate in JSON string".to_string());
                            }
                            let cp =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid Unicode codepoint".to_string())?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "unpaired surrogate in JSON string".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("invalid JSON escape '\\{}'", other as char)),
                }
            } else if b < 0x20 {
                return Err("unescaped control character in JSON string".to_string());
            } else if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                let rest = std::str::from_utf8(&self.src[self.pos..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.src.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.src.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at offset {}", start)),
        }

        let mut is_float = false;
        if self.src.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.src.get(self.pos), Some(b'0'..=b'9')) {
                return Err(format!(
                    "invalid fractional JSON number at offset {}",
                    start
                ));
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.src.get(self.pos), Some(b'e') | Some(b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.src.get(self.pos), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            if !matches!(self.src.get(self.pos), Some(b'0'..=b'9')) {
                return Err(format!(
                    "invalid exponent in JSON number at offset {}",
                    start
                ));
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }

        let raw = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| "invalid UTF-8 in number".to_string())?;
        if is_float {
            let f: f64 = raw
                .parse()
                .map_err(|_| format!("invalid float '{}'", raw))?;
            if !f.is_finite() {
                return Err(format!("non-finite float '{}'", raw));
            }
            Ok(JsonValue::Float(f))
        } else if let Ok(n) = raw.parse::<i64>() {
            Ok(JsonValue::Int(n))
        } else if let Ok(n) = raw.parse::<u64>() {
            Ok(JsonValue::UInt(n))
        } else {
            let f: f64 = raw
                .parse()
                .map_err(|_| format!("out-of-range integer '{}'", raw))?;
            Ok(JsonValue::Float(f))
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (slot, bytes) in w.iter_mut().take(16).zip(chunk.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*bytes);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push_str(&format!("{:02x}", byte));
    }
    hex
}

/// Compute deterministic SHA-256 fingerprint matching
/// `contracts.v1.contract_validator.compute_tool_call_fingerprint`.
pub fn compute_tool_call_fingerprint(tool_name: &str, json_args: &str) -> Result<String, String> {
    let parsed_args = if json_args.trim().is_empty() {
        JsonValue::Object(BTreeMap::new())
    } else {
        match JsonParser::new(json_args).parse_all()? {
            JsonValue::Null => JsonValue::Object(BTreeMap::new()),
            obj @ JsonValue::Object(_) => obj,
            _ => return Err("json_args must be a JSON object or null".to_string()),
        }
    };

    let mut payload = BTreeMap::new();
    payload.insert("args".to_string(), parsed_args);
    payload.insert("tool".to_string(), JsonValue::Str(tool_name.to_string()));

    let mut canonical = String::new();
    JsonValue::Object(payload).write_canonical(&mut canonical);
    Ok(sha256_hex(canonical.as_bytes()))
}

// ---------------------------------------------------------------------------
// Permission gate evaluator
// ---------------------------------------------------------------------------

pub fn evaluate_permission(
    autonomy_mode: &str,
    permission_tier: &str,
    inside_authorized_sandbox: bool,
    requires_confirmation_in_hybrid: bool,
) -> PermissionDecision {
    if !ALLOWED_AUTONOMY_MODES.contains(&autonomy_mode) {
        return PermissionDecision {
            decision: "deny".to_string(),
            reason: format!("unknown_autonomy_mode:{}", autonomy_mode),
        };
    }
    if !ALLOWED_PERMISSION_TIERS.contains(&permission_tier) {
        return PermissionDecision {
            decision: "deny".to_string(),
            reason: format!("unknown_permission_tier:{}", permission_tier),
        };
    }

    match autonomy_mode {
        "manual" => {
            if permission_tier == "read_only" {
                PermissionDecision {
                    decision: "allow".to_string(),
                    reason: "manual_read_only_allowed".to_string(),
                }
            } else {
                PermissionDecision {
                    decision: "require_approval".to_string(),
                    reason: format!("manual_gate:{}", permission_tier),
                }
            }
        }
        "hybrid" => {
            if matches!(permission_tier, "read_only" | "network_read") {
                PermissionDecision {
                    decision: "allow".to_string(),
                    reason: format!("hybrid_safe_read:{}", permission_tier),
                }
            } else if permission_tier == "workspace_write" && !requires_confirmation_in_hybrid {
                PermissionDecision {
                    decision: "allow".to_string(),
                    reason: "hybrid_preapproved_workspace_write".to_string(),
                }
            } else {
                PermissionDecision {
                    decision: "require_approval".to_string(),
                    reason: format!("hybrid_gate:{}", permission_tier),
                }
            }
        }
        "autonomous" => {
            if !inside_authorized_sandbox && permission_tier != "read_only" {
                PermissionDecision {
                    decision: "require_approval".to_string(),
                    reason: "autonomous_outside_sandbox".to_string(),
                }
            } else if permission_tier == "destructive" {
                PermissionDecision {
                    decision: "require_approval".to_string(),
                    reason: "destructive_always_gated".to_string(),
                }
            } else {
                PermissionDecision {
                    decision: "allow".to_string(),
                    reason: "autonomous_sandbox_allowed".to_string(),
                }
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Workspace recursive text search
// ---------------------------------------------------------------------------

fn is_within_canonical_root(root_real: &Path, candidate: &Path) -> bool {
    let cand_str = candidate.to_string_lossy();
    let root_str = root_real.to_string_lossy();
    check_workspace_path_safe(&root_str, &cand_str).safe
}

fn is_probably_binary_file(path: &Path) -> std::io::Result<bool> {
    let mut file = File::open(path)?;
    let mut buf = [0u8; BINARY_PROBE_BYTES];
    let n = file.read(&mut buf)?;
    Ok(buf[..n].contains(&0))
}

fn relative_forward_path(root_real: &Path, file_real: &Path) -> String {
    if let Ok(rel) = file_real.strip_prefix(root_real) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    file_real.to_string_lossy().replace('\\', "/")
}

fn search_dir_recursive(
    root_real: &Path,
    dir_real: &Path,
    pattern: &str,
    max_results: usize,
    visited_dirs: &mut HashSet<PathBuf>,
    results: &mut Vec<SearchMatch>,
) {
    if results.len() >= max_results || !visited_dirs.insert(dir_real.to_path_buf()) {
        return;
    }

    let entries = match fs::read_dir(dir_real) {
        Ok(rd) => rd,
        Err(_) => return,
    };

    let mut children: Vec<(String, PathBuf, bool)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let is_symlink = entry.file_type().map(|ft| ft.is_symlink()).unwrap_or(false);
        children.push((name, path, is_symlink));
    }
    children.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path, is_symlink) in children {
        if results.len() >= max_results {
            break;
        }

        let resolved = if is_symlink {
            let check =
                check_workspace_path_safe(&root_real.to_string_lossy(), &path.to_string_lossy());
            if !check.safe {
                continue;
            }
            PathBuf::from(check.reason)
        } else {
            path
        };

        let meta = match fs::metadata(&resolved) {
            Ok(m) => m,
            Err(_) => continue,
        };

        if meta.is_dir() {
            if SKIP_SEARCH_DIRS.contains(&name.as_str()) {
                continue;
            }
            let dir_canon = match fs::canonicalize(&resolved) {
                Ok(c) => strip_windows_verbatim_prefix(&c),
                Err(_) => continue,
            };
            if !is_within_canonical_root(root_real, &dir_canon) {
                continue;
            }
            search_dir_recursive(
                root_real,
                &dir_canon,
                pattern,
                max_results,
                visited_dirs,
                results,
            );
        } else if meta.is_file() {
            if is_symlink && !is_within_canonical_root(root_real, &resolved) {
                continue;
            }
            if matches!(is_probably_binary_file(&resolved), Ok(true) | Err(_)) {
                continue;
            }
            let content = match fs::read_to_string(&resolved) {
                Ok(text) => text,
                Err(_) => continue,
            };
            let rel_path = relative_forward_path(root_real, &resolved);
            for (idx, line) in content.lines().enumerate() {
                if line.contains(pattern) {
                    results.push(SearchMatch {
                        file: rel_path.clone(),
                        line: idx + 1,
                        text: line.to_string(),
                    });
                    if results.len() >= max_results {
                        break;
                    }
                }
            }
        }
    }
}

/// Recursively search UTF-8 text files under `workspace_root` for `pattern`.
pub fn search_workspace(
    workspace_root: &str,
    pattern: &str,
    max_results: usize,
) -> Result<Vec<SearchMatch>, String> {
    if workspace_root.trim().is_empty() {
        return Err("empty_workspace_root".to_string());
    }
    if pattern.is_empty() {
        return Err("empty_search_pattern".to_string());
    }
    if max_results == 0 {
        return Ok(Vec::new());
    }

    let root_canon = fs::canonicalize(workspace_root)
        .map_err(|e| format!("failed to open workspace_root: {}", e))?;
    let root_real = strip_windows_verbatim_prefix(&root_canon);
    if !root_real.is_dir() {
        return Err("workspace_root is not a directory".to_string());
    }

    let mut visited_dirs = HashSet::new();
    let mut results = Vec::new();
    search_dir_recursive(
        &root_real,
        &root_real,
        pattern,
        max_results,
        &mut visited_dirs,
        &mut results,
    );
    Ok(results)
}

pub fn search_matches_to_json(matches: &[SearchMatch]) -> String {
    let mut out = String::from("[");
    for (idx, item) in matches.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&item.to_json());
    }
    out.push(']');
    out
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "exynova_guard_test_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        strip_windows_verbatim_prefix(&fs::canonicalize(&dir).unwrap())
    }

    #[test]
    fn test_version_json() {
        assert_eq!(
            version_json(),
            "{\"name\":\"exynova-guard\",\"version\":\"0.1.0\"}"
        );
    }

    #[test]
    fn test_check_path_blocks_traversal_and_prefix_collision() {
        let base = make_temp_dir("path_guard");
        let workspace = base.join("ExyNova");
        let evil_sibling = base.join("ExyNova_evil");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&evil_sibling).unwrap();

        let ws_str = workspace.to_string_lossy().into_owned();

        let ok_rel = check_workspace_path_safe(&ws_str, "src/main.rs");
        assert!(
            ok_rel.safe,
            "expected relative path to be safe: {:?}",
            ok_rel
        );

        let ok_dotdot = check_workspace_path_safe(&ws_str, "sub/../ok.txt");
        assert!(
            ok_dotdot.safe,
            "expected internal .. to be safe: {:?}",
            ok_dotdot
        );

        assert_eq!(
            check_workspace_path_safe(&ws_str, ""),
            PathCheckResult {
                safe: false,
                reason: "empty_path".to_string()
            }
        );
        assert_eq!(
            check_workspace_path_safe(&ws_str, "a\0b"),
            PathCheckResult {
                safe: false,
                reason: "nul_byte_in_path".to_string()
            }
        );
        assert_eq!(
            check_workspace_path_safe(&ws_str, r"\\server\share\file"),
            PathCheckResult {
                safe: false,
                reason: "unc_or_device_path_blocked".to_string()
            }
        );
        assert_eq!(
            check_workspace_path_safe(&ws_str, "//server/share/file"),
            PathCheckResult {
                safe: false,
                reason: "unc_or_device_path_blocked".to_string()
            }
        );

        let trav = check_workspace_path_safe(&ws_str, "../secret.txt");
        assert!(!trav.safe);
        assert_eq!(trav.reason, "workspace_escape_blocked");

        let prefix_rel = check_workspace_path_safe(&ws_str, "../ExyNova_evil/payload.txt");
        assert!(!prefix_rel.safe);
        assert_eq!(prefix_rel.reason, "workspace_escape_blocked");

        let evil_abs = evil_sibling.join("payload.txt");
        let prefix_abs = check_workspace_path_safe(&ws_str, &evil_abs.to_string_lossy());
        assert!(!prefix_abs.safe);
        assert_eq!(prefix_abs.reason, "workspace_escape_blocked");

        if cfg!(windows) {
            let ws_drive = extract_drive_letter(&ws_str).unwrap_or(b'c');
            let other_drive = if ws_drive == b'z' { 'y' } else { 'z' };
            let drive_esc =
                check_workspace_path_safe(&ws_str, &format!("{}:\\secret.txt", other_drive));
            assert!(!drive_esc.safe);
            assert_eq!(drive_esc.reason, "drive_escape_blocked");

            let drive_rel = check_workspace_path_safe(&ws_str, "c:relative.txt");
            assert!(!drive_rel.safe);
            assert_eq!(drive_rel.reason, "drive_escape_blocked");
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn test_check_path_symlink_escape() {
        let base = make_temp_dir("symlink_guard");
        let workspace = base.join("ws");
        let outside = base.join("outside");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("secret.txt"), "topsecret").unwrap();

        let link_path = workspace.join("escape_link");
        #[cfg(windows)]
        {
            if std::os::windows::fs::symlink_dir(&outside, &link_path).is_err() {
                let status = std::process::Command::new("cmd")
                    .args([
                        "/c",
                        "mklink",
                        "/J",
                        &link_path.to_string_lossy(),
                        &outside.to_string_lossy(),
                    ])
                    .output()
                    .expect("failed to invoke cmd mklink /J");
                assert!(
                    status.status.success(),
                    "failed to create symlink or junction for test"
                );
            }
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, &link_path).expect("failed to create symlink");
        }

        let ws_str = workspace.to_string_lossy().into_owned();
        let res = check_workspace_path_safe(&ws_str, "escape_link/secret.txt");
        assert!(
            !res.safe,
            "symlink/junction escape should be blocked: {:?}",
            res
        );
        assert_eq!(res.reason, "workspace_escape_blocked");

        let res_missing = check_workspace_path_safe(&ws_str, "escape_link/new_file.txt");
        assert!(
            !res_missing.safe,
            "symlink/junction escape for new file should be blocked: {:?}",
            res_missing
        );
        assert_eq!(res_missing.reason, "workspace_escape_blocked");

        // Search must also skip directories linked outside workspace_root
        let found = search_workspace(&ws_str, "topsecret", 10).unwrap();
        assert!(
            found.is_empty(),
            "search must not traverse symlink/junction outside workspace: {:?}",
            found
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn test_redact_secrets_all_patterns() {
        let input = concat!(
            "or=sk-or-v1-abcDEF1234567890 ",
            "ant=sk-ant-api03-1234567890ab ",
            "sk=sk-proj1234567890abcdef ",
            "nv=nvapi-1234567890abcdef12 ",
            "goog=AIzaSyDummyKey1234567890123 ",
            "hf=hf_AbCdEfGhIjKlMnOpQr ",
            "ghp=ghp_1234567890abcdef1234 ",
            "pat=github_pat_1234567890abcdef1234 ",
            "auth=bearer eyJhbGciOiJIUzI1NiJ9.payload.sig."
        );
        let got = redact_secrets(input);
        let expected = concat!(
            "or=[REDACTED_OPENROUTER_KEY] ",
            "ant=[REDACTED_ANTHROPIC_KEY] ",
            "sk=[REDACTED_API_KEY] ",
            "nv=[REDACTED_NVIDIA_KEY] ",
            "goog=[REDACTED_GOOGLE_KEY] ",
            "hf=[REDACTED_HF_TOKEN] ",
            "ghp=[REDACTED_GH_TOKEN] ",
            "pat=[REDACTED_GH_PAT] ",
            "auth=Bearer [REDACTED_TOKEN]."
        );
        assert_eq!(got, expected);

        // Word boundaries & minimum length checks
        let safe_text = "mysk-1234567890abcdef sk-short Bearer shorttoken";
        assert_eq!(redact_secrets(safe_text), safe_text);

        // Specific prefix inside Bearer header matches specific redaction first (like contract_validator.py)
        let bearer_sk = "Authorization: Bearer sk-or-v1-abcdefghijkl1234";
        assert_eq!(
            redact_secrets(bearer_sk),
            "Authorization: Bearer [REDACTED_OPENROUTER_KEY]"
        );
    }

    #[test]
    fn test_sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_fingerprint_matches_canonical_json_sha256() {
        // Equivalent key reorderings must yield the same fingerprint
        let fp1 = compute_tool_call_fingerprint(
            "run_cmd",
            r#"{"z": 1, "a": {"y": true, "x": "hello\nworld"}, "arr": [3, 1.5, null]}"#,
        )
        .unwrap();
        let fp2 = compute_tool_call_fingerprint(
            "run_cmd",
            r#"{"arr":[3,1.5,null],"a":{"x":"hello\nworld","y":true},"z":1}"#,
        )
        .unwrap();
        assert_eq!(fp1, fp2);

        // Canonical payload for ("read_file", {"b": 2, "a": "ä"}) is:
        // {"args":{"a":"ä","b":2},"tool":"read_file"}
        let expected_canonical = "{\"args\":{\"a\":\"ä\",\"b\":2},\"tool\":\"read_file\"}";
        let expected_hex = sha256_hex(expected_canonical.as_bytes());
        let fp_unicode =
            compute_tool_call_fingerprint("read_file", r#"{"b": 2, "a": "\u00e4"}"#).unwrap();
        assert_eq!(fp_unicode, expected_hex);

        // null / empty args normalize to {}
        let fp_null = compute_tool_call_fingerprint("ping", "null").unwrap();
        let fp_empty = compute_tool_call_fingerprint("ping", "{}").unwrap();
        assert_eq!(fp_null, fp_empty);
        assert_eq!(fp_null, sha256_hex(br#"{"args":{},"tool":"ping"}"#));
    }

    #[test]
    fn test_evaluate_permission_matrix() {
        assert_eq!(
            evaluate_permission("unknown", "read_only", false, true).decision,
            "deny"
        );
        assert_eq!(
            evaluate_permission("manual", "bad_tier", false, true).decision,
            "deny"
        );

        assert_eq!(
            evaluate_permission("manual", "read_only", false, true),
            PermissionDecision {
                decision: "allow".to_string(),
                reason: "manual_read_only_allowed".to_string(),
            }
        );
        assert_eq!(
            evaluate_permission("manual", "workspace_write", true, true).decision,
            "require_approval"
        );

        assert_eq!(
            evaluate_permission("hybrid", "network_read", false, true).decision,
            "allow"
        );
        assert_eq!(
            evaluate_permission("hybrid", "workspace_write", false, true).decision,
            "require_approval"
        );
        assert_eq!(
            evaluate_permission("hybrid", "workspace_write", false, false).decision,
            "allow"
        );

        assert_eq!(
            evaluate_permission("autonomous", "read_only", false, true).decision,
            "allow"
        );
        assert_eq!(
            evaluate_permission("autonomous", "terminal_exec", false, true),
            PermissionDecision {
                decision: "require_approval".to_string(),
                reason: "autonomous_outside_sandbox".to_string(),
            }
        );
        assert_eq!(
            evaluate_permission("autonomous", "terminal_exec", true, true).decision,
            "allow"
        );
        assert_eq!(
            evaluate_permission("autonomous", "destructive", true, true),
            PermissionDecision {
                decision: "require_approval".to_string(),
                reason: "destructive_always_gated".to_string(),
            }
        );
    }

    #[test]
    fn test_search_workspace_skips_ignored_dirs_and_binaries() {
        let base = make_temp_dir("search");
        let ws = base.join("repo");
        fs::create_dir_all(ws.join("src")).unwrap();
        for skip in SKIP_SEARCH_DIRS {
            let d = ws.join(skip);
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join("ignored.txt"), "NEEDLE in ignored dir\n").unwrap();
        }
        fs::write(ws.join("src/lib.rs"), "fn alpha() {}\n// NEEDLE one\n").unwrap();
        fs::write(ws.join("src/mod.rs"), "// NEEDLE two\n// NEEDLE three\n").unwrap();
        fs::write(ws.join("src/blob.bin"), b"\x00\x01NEEDLE\x02\x00").unwrap();

        let all = search_workspace(&ws.to_string_lossy(), "NEEDLE", 10).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].file, "src/lib.rs");
        assert_eq!(all[0].line, 2);
        assert_eq!(all[1].file, "src/mod.rs");
        assert_eq!(all[1].line, 1);
        assert_eq!(all[2].line, 2);

        let limited = search_workspace(&ws.to_string_lossy(), "NEEDLE", 2).unwrap();
        assert_eq!(limited.len(), 2);

        let _ = fs::remove_dir_all(&base);
    }
}
