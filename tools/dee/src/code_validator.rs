use serde::{Deserialize, Serialize};

/// Result of code syntax & structural integrity verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeIntegrityReport {
    pub is_valid: bool,
    pub detected_language: Option<String>,
    pub total_lines: usize,
    pub code_lines: usize,
    pub comment_lines: usize,
    pub comment_ratio: f64,
    pub is_minified_bundle: bool,
    pub is_truncated: bool,
    pub syntax_defects: Vec<String>,
}

/// Deterministic code syntax, bracket balance, and minified boilerplate analyzer.
pub struct CodeValidator;

impl CodeValidator {
    /// Extracts interior code blocks from Markdown triple-backtick fences (``` ... ```).
    pub fn extract_fenced_code_blocks(text: &str) -> Vec<(Option<String>, String)> {
        let mut blocks = Vec::new();
        let mut in_fence = false;
        let mut current_lang: Option<String> = None;
        let mut current_lines: Vec<&str> = Vec::new();

        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("```") {
                if in_fence {
                    blocks.push((current_lang.take(), current_lines.join("\n")));
                    current_lines.clear();
                    in_fence = false;
                } else {
                    let info = trimmed.trim_start_matches('`').trim();
                    current_lang = if info.is_empty() {
                        None
                    } else {
                        info.split_whitespace().next().map(|s| s.to_ascii_lowercase())
                    };
                    in_fence = true;
                }
            } else if in_fence {
                current_lines.push(line);
            }
        }

        if in_fence && !current_lines.is_empty() {
            blocks.push((current_lang.take(), current_lines.join("\n")));
        }

        blocks
    }

    /// Validates only fenced code blocks in a Markdown document (falls back to `validate_code` if no fences exist).
    pub fn validate_fenced_blocks(text: &str) -> CodeIntegrityReport {
        let blocks = Self::extract_fenced_code_blocks(text);
        if blocks.is_empty() {
            return Self::validate_code(text);
        }

        let mut total_lines = 0usize;
        let mut code_lines = 0usize;
        let mut comment_lines = 0usize;
        let mut is_minified_bundle = false;
        let mut is_truncated = false;
        let mut detected_language: Option<String> = None;
        let mut syntax_defects = Vec::new();

        for (lang_hint, block) in blocks {
            // Skip plain prose / diff / output / markdown fenced blocks from strict code syntax checks
            if let Some(ref lang) = lang_hint {
                if matches!(
                    lang.as_str(),
                    "text" | "txt" | "plaintext" | "markdown" | "md" | "diff" | "log" | "console" | "output" | "csv"
                ) {
                    continue;
                }
            }
            let rep = Self::validate_code(&block);
            total_lines += rep.total_lines;
            code_lines += rep.code_lines;
            comment_lines += rep.comment_lines;
            is_minified_bundle |= rep.is_minified_bundle;
            is_truncated |= rep.is_truncated;
            if detected_language.is_none() {
                detected_language = rep.detected_language.or(lang_hint);
            }
            syntax_defects.extend(rep.syntax_defects);
        }

        let comment_ratio = if code_lines + comment_lines > 0 {
            comment_lines as f64 / (code_lines + comment_lines) as f64
        } else {
            0.0
        };

        CodeIntegrityReport {
            is_valid: syntax_defects.is_empty(),
            detected_language,
            total_lines,
            code_lines,
            comment_lines,
            comment_ratio,
            is_minified_bundle,
            is_truncated,
            syntax_defects,
        }
    }

    /// Returns true if a single quote at `chars[i]` is a Rust lifetime (e.g. `'a`, `'static`, `&'a`, `<'a`)
    /// rather than a character/string literal.
    fn is_rust_lifetime(chars: &[char], i: usize, is_rust: bool) -> bool {
        let len = chars.len();
        if i + 1 >= len {
            return false;
        }
        let next = chars[i + 1];
        if !(next.is_ascii_alphabetic() || next == '_') {
            return false;
        }
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let lifetime_context = is_rust
            || matches!(prev, Some('&') | Some('<') | Some(',') | Some('+'));
        if !lifetime_context {
            return false;
        }
        // Check if this is actually a single-character literal like `'a'`
        if i + 2 < len && chars[i + 2] == '\'' {
            return false;
        }
        true
    }

    /// Evaluates a code block or script for structural integrity, bracket balance, and quality.
    pub fn validate_code(code: &str) -> CodeIntegrityReport {
        let mut defects = Vec::new();
        let lines: Vec<&str> = code.lines().collect();
        let total_lines = lines.len();

        if total_lines == 0 || code.trim().is_empty() {
            return CodeIntegrityReport {
                is_valid: true,
                detected_language: None,
                total_lines: 0,
                code_lines: 0,
                comment_lines: 0,
                comment_ratio: 0.0,
                is_minified_bundle: false,
                is_truncated: false,
                syntax_defects: Vec::new(),
            };
        }

        // 1. Minified bundle detection (e.g., web assets with extreme line lengths)
        let mut max_line_len = 0usize;
        let mut long_lines = 0usize;
        for line in &lines {
            let len = line.len();
            if len > max_line_len {
                max_line_len = len;
            }
            if len > 350 {
                long_lines += 1;
            }
        }

        let is_minified = max_line_len > 500 || (long_lines > 0 && total_lines <= 5);
        if is_minified {
            defects.push(format!("Detected minified code bundle (max line length {} chars)", max_line_len));
        }

        // 2. Language heuristic detection & comment line counting
        let mut comment_lines = 0usize;
        let mut code_lines = 0usize;
        let mut detected_lang: Option<&str> = None;

        for line in &lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            if trimmed.starts_with("//")
                || (trimmed.starts_with('#') && !trimmed.starts_with("#[") && !trimmed.starts_with("#![") && !trimmed.starts_with("#include"))
                || trimmed.starts_with("/*")
                || trimmed.starts_with('*')
                || trimmed.starts_with("--")
            {
                comment_lines += 1;
            } else {
                code_lines += 1;
            }

            if detected_lang.is_none() {
                if trimmed.starts_with("def ") || trimmed.starts_with("import ") || (trimmed.starts_with("class ") && trimmed.ends_with(':')) {
                    detected_lang = Some("python");
                } else if trimmed.starts_with("fn ")
                    || trimmed.starts_with("pub fn ")
                    || trimmed.starts_with("use std::")
                    || trimmed.starts_with("impl ")
                    || trimmed.starts_with("struct ")
                {
                    detected_lang = Some("rust");
                } else if trimmed.starts_with("function ") || trimmed.starts_with("const ") || trimmed.starts_with("let ") {
                    detected_lang = Some("javascript");
                } else if trimmed.starts_with("#include ") {
                    detected_lang = Some("c_cpp");
                } else if trimmed.starts_with("SELECT ") || trimmed.starts_with("CREATE TABLE") {
                    detected_lang = Some("sql");
                }
            }
        }

        let comment_ratio = if code_lines + comment_lines > 0 {
            comment_lines as f64 / (code_lines + comment_lines) as f64
        } else {
            0.0
        };

        let is_rust = detected_lang == Some("rust");

        // 3. Comment-, escape-, triple-quote-, and lifetime-aware balanced delimiter check: (), [], {}
        let chars: Vec<char> = code.chars().collect();
        let n = chars.len();
        let mut paren_stack = Vec::new();
        let mut in_string = false;
        let mut in_triple_string = false;
        let mut string_delim = ' ';
        let mut in_line_comment = false;
        let mut in_block_comment = false;

        let mut i = 0usize;
        while i < n {
            let ch = chars[i];

            if in_line_comment {
                if ch == '\n' {
                    in_line_comment = false;
                }
                i += 1;
                continue;
            }

            if in_block_comment {
                if ch == '*' && i + 1 < n && chars[i + 1] == '/' {
                    in_block_comment = false;
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }

            if in_string {
                if ch == '\\' && i + 1 < n {
                    // Properly skip escaped characters including `\\` and `\"`
                    i += 2;
                    continue;
                }
                if in_triple_string {
                    if ch == string_delim
                        && i + 2 < n
                        && chars[i + 1] == string_delim
                        && chars[i + 2] == string_delim
                    {
                        in_string = false;
                        in_triple_string = false;
                        i += 3;
                        continue;
                    }
                } else if ch == string_delim {
                    in_string = false;
                }
                i += 1;
                continue;
            }

            // Detect comment starts outside strings
            if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
                in_line_comment = true;
                i += 2;
                continue;
            }
            if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
                in_block_comment = true;
                i += 2;
                continue;
            }
            if ch == '-' && i + 1 < n && chars[i + 1] == '-' {
                let next_after = chars.get(i + 2).copied();
                if matches!(next_after, Some(' ') | Some('\t') | Some('-') | Some('\n') | None) {
                    in_line_comment = true;
                    i += 2;
                    continue;
                }
            }
            if ch == '#' && !(i + 1 < n && (chars[i + 1] == '[' || chars[i + 1] == '!')) {
                in_line_comment = true;
                i += 1;
                continue;
            }

            match ch {
                '"' | '\'' => {
                    if ch == '\'' {
                        // Ignore English contractions (e.g. `don't`, `it's`) and Rust lifetimes (`&'a`, `'static`)
                        let prev_is_alnum = i > 0 && chars[i - 1].is_alphanumeric();
                        if prev_is_alnum || Self::is_rust_lifetime(&chars, i, is_rust) {
                            i += 1;
                            continue;
                        }
                    }
                    if i + 2 < n && chars[i + 1] == ch && chars[i + 2] == ch {
                        in_string = true;
                        in_triple_string = true;
                        string_delim = ch;
                        i += 3;
                        continue;
                    }
                    in_string = true;
                    in_triple_string = false;
                    string_delim = ch;
                }
                '(' | '[' | '{' => {
                    paren_stack.push(ch);
                }
                ')' => {
                    if paren_stack.pop() != Some('(') {
                        defects.push("Unmatched closing parenthesis ')'".to_string());
                        break;
                    }
                }
                ']' => {
                    if paren_stack.pop() != Some('[') {
                        defects.push("Unmatched closing bracket ']'".to_string());
                        break;
                    }
                }
                '}' => {
                    if paren_stack.pop() != Some('{') {
                        defects.push("Unmatched closing brace '}'".to_string());
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }

        if in_string {
            defects.push("Unclosed string literal".to_string());
        }

        let is_truncated = !paren_stack.is_empty();
        if is_truncated {
            defects.push(format!("Truncated code structure ({} unclosed delimiters: {:?})", paren_stack.len(), paren_stack));
        }

        let is_valid = defects.is_empty();

        CodeIntegrityReport {
            is_valid,
            detected_language: detected_lang.map(|s| s.to_string()),
            total_lines,
            code_lines,
            comment_lines,
            comment_ratio,
            is_minified_bundle: is_minified,
            is_truncated,
            syntax_defects: defects,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_python_passes() {
        let py = "def add(a: int, b: int) -> int:\n    # Computes sum of integers\n    return a + b\n";
        let report = CodeValidator::validate_code(py);
        assert!(report.is_valid);
        assert_eq!(report.detected_language.as_deref(), Some("python"));
        assert!(report.comment_ratio > 0.20);
        assert!(!report.is_minified_bundle);
    }

    #[test]
    fn test_truncated_code_fails() {
        let truncated = "fn main() {\n    let x = [1, 2, 3;\n";
        let report = CodeValidator::validate_code(truncated);
        assert!(!report.is_valid);
        assert!(report.is_truncated);
    }

    #[test]
    fn test_minified_bundle_fails() {
        let minified = format!("const a=1;const b=2;function c(d,e){{return d+e;}}{}", "x".repeat(600));
        let report = CodeValidator::validate_code(&minified);
        assert!(!report.is_valid);
        assert!(report.is_minified_bundle);
    }

    #[test]
    fn test_comments_escapes_and_rust_lifetimes_pass() {
        let rust_code = "fn borrow<'a>(input: &'a str) -> &'a str {\n    // Don't panic on escaped backslashes\n    let sep = \"\\\\\";\n    if input.contains(sep) { input } else { \"ok\" }\n}\n";
        let report = CodeValidator::validate_code(rust_code);
        assert!(report.is_valid, "Valid Rust with lifetimes, comments, and escapes must pass: {:?}", report.syntax_defects);
    }

    #[test]
    fn test_validate_fenced_blocks_ignores_prose_contractions() {
        let md = "It's important that you don't ignore edge cases (e.g., item 1) when coding:\n```python\ndef safe_div(a, b):\n    # Don't divide by zero\n    return a / b if b != 0 else 0\n```\nThat's all!";
        let report = CodeValidator::validate_fenced_blocks(md);
        assert!(report.is_valid, "Markdown with contractions outside fenced code must pass: {:?}", report.syntax_defects);
    }
}
