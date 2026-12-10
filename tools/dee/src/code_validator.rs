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

/// Deterministic code syntax, bracket balance, and lightweight multi-language compiler analyzer.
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
            let rep = Self::validate_code_with_hint(&block, lang_hint.as_deref());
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

    /// Normalizes a language tag or hint into a canonical DeepCode language identifier.
    fn normalize_lang_hint(hint: &str) -> Option<&'static str> {
        match hint.trim().to_ascii_lowercase().as_str() {
            "py" | "python" | "python3" => Some("python"),
            "rs" | "rust" => Some("rust"),
            "ts" | "tsx" | "typescript" => Some("typescript"),
            "js" | "jsx" | "javascript" | "node" => Some("javascript"),
            "go" | "golang" => Some("go"),
            "cpp" | "c++" | "cxx" | "cc" | "hpp" => Some("cpp"),
            "c" | "h" => Some("c"),
            "c_cpp" => Some("c_cpp"),
            "java" => Some("java"),
            "sql" => Some("sql"),
            _ => None,
        }
    }

    /// Detects the programming language from source lines across the 8 DeepCode languages + SQL.
    pub fn detect_language(lines: &[&str], hint: Option<&str>) -> Option<&'static str> {
        if let Some(h) = hint.and_then(Self::normalize_lang_hint) {
            return Some(h);
        }

        let mut has_c_include = false;
        let mut has_cpp_marker = false;
        let mut has_ts_marker = false;
        let mut has_js_marker = false;

        for line in lines {
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with("//")
                || trimmed.starts_with("/*")
                || trimmed.starts_with('*')
                || (trimmed.starts_with('#')
                    && !trimmed.starts_with("#include")
                    && !trimmed.starts_with("#define")
                    && !trimmed.starts_with("#[")
                    && !trimmed.starts_with("#!["))
            {
                continue;
            }

            if trimmed.starts_with("package ") && !trimmed.ends_with(';') {
                return Some("go");
            }
            if trimmed.starts_with("func ") || trimmed.contains(" := ") {
                return Some("go");
            }
            if trimmed.starts_with("public class ")
                || trimmed.starts_with("private class ")
                || trimmed.starts_with("import java.")
                || trimmed.contains("System.out.")
                || trimmed.contains("public static void main(")
            {
                return Some("java");
            }
            if trimmed.starts_with("fn ")
                || trimmed.starts_with("pub fn ")
                || trimmed.starts_with("pub async fn ")
                || trimmed.starts_with("use std::")
                || trimmed.starts_with("use crate::")
                || trimmed.starts_with("impl ")
                || trimmed.starts_with("impl<")
                || trimmed.starts_with("#[derive(")
                || trimmed.starts_with("let mut ")
            {
                return Some("rust");
            }
            if trimmed.starts_with("def ")
                || trimmed.starts_with("async def ")
                || (trimmed.starts_with("from ") && trimmed.contains(" import "))
                || (trimmed.starts_with("class ") && trimmed.ends_with(':'))
                || trimmed.starts_with("elif ")
            {
                return Some("python");
            }
            if trimmed.starts_with("#include ") {
                has_c_include = true;
                if trimmed.contains("<iostream>")
                    || trimmed.contains("<vector>")
                    || trimmed.contains("<string>")
                    || trimmed.contains("<algorithm>")
                    || trimmed.contains("<map>")
                    || trimmed.contains("<memory>")
                {
                    has_cpp_marker = true;
                }
            }
            if trimmed.starts_with("template<")
                || trimmed.starts_with("template <")
                || trimmed.starts_with("namespace ")
                || trimmed.starts_with("using namespace ")
                || trimmed.contains("std::")
                || trimmed.contains("cout <<")
            {
                has_cpp_marker = true;
            }
            if trimmed.starts_with("interface ")
                || trimmed.starts_with("export interface ")
                || trimmed.starts_with("type ")
                || trimmed.starts_with("export type ")
                || trimmed.contains(": string")
                || trimmed.contains(": number")
                || trimmed.contains(": boolean")
            {
                has_ts_marker = true;
            }
            if trimmed.starts_with("function ")
                || trimmed.starts_with("export function ")
                || trimmed.starts_with("const ")
                || trimmed.starts_with("let ")
                || trimmed.starts_with("var ")
                || trimmed.contains("console.log(")
                || trimmed.contains("module.exports")
            {
                has_js_marker = true;
            }
            if trimmed.starts_with("SELECT ") || trimmed.starts_with("CREATE TABLE") {
                return Some("sql");
            }
        }

        if has_cpp_marker {
            return Some("cpp");
        }
        if has_c_include {
            return Some("c_cpp");
        }
        if has_ts_marker {
            return Some("typescript");
        }
        if has_js_marker {
            return Some("javascript");
        }
        for line in lines {
            let trimmed = line.trim();
            if trimmed.starts_with("import ") && !trimmed.ends_with(';') && !trimmed.contains('{') {
                return Some("python");
            }
            if trimmed.starts_with("struct ") {
                return Some("rust");
            }
        }
        None
    }

    /// Lightweight per-language compiler & grammar verification for DeepCode languages.
    fn validate_language_syntax(lang: &str, lines: &[&str], defects: &mut Vec<String>) {
        // 0. Universal unresolved git merge conflict marker check
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("<<<<<<< ")
                || trimmed.starts_with(">>>>>>> ")
                || trimmed == "======="
            {
                defects.push(format!(
                    "Unresolved git merge conflict marker on line {}",
                    idx + 1
                ));
                break;
            }
        }

        match lang {
            "python" => Self::validate_python_syntax(lines, defects),
            "rust" => Self::validate_rust_syntax(lines, defects),
            "go" => Self::validate_go_syntax(lines, defects),
            "c" | "cpp" | "c_cpp" => Self::validate_c_cpp_syntax(lines, defects),
            "java" => Self::validate_java_syntax(lines, defects),
            "typescript" | "javascript" => Self::validate_ts_js_syntax(lines, defects),
            _ => {}
        }
    }

    /// Strips trailing Python `#` comment outside of string literals on a single line.
    fn strip_python_line_comment(line: &str) -> &str {
        let mut in_single = false;
        let mut in_double = false;
        let mut escaped = false;
        for (byte_idx, ch) in line.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' {
                escaped = true;
                continue;
            }
            if ch == '\'' && !in_double {
                in_single = !in_single;
            } else if ch == '"' && !in_single {
                in_double = !in_double;
            } else if ch == '#' && !in_single && !in_double {
                return line[..byte_idx].trim_end();
            }
        }
        line.trim_end()
    }

    fn validate_python_syntax(lines: &[&str], defects: &mut Vec<String>) {
        let mut open_multiline_parens: isize = 0;
        let mut in_triple_quote = false;
        let mut triple_delim = "";
        let mut expect_indented_block: Option<(usize, usize)> = None; // (line_num, parent_indent)

        for (idx, raw_line) in lines.iter().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }

            // Track multiline triple-quoted docstrings
            if in_triple_quote {
                if trimmed.contains(triple_delim) {
                    in_triple_quote = false;
                }
                continue;
            }
            for delim in ["\"\"\"", "'''"] {
                let count = trimmed.matches(delim).count();
                if count % 2 == 1 {
                    in_triple_quote = true;
                    triple_delim = delim;
                    break;
                }
            }
            if in_triple_quote {
                continue;
            }

            let indent = raw_line
                .chars()
                .take_while(|&c| c == ' ' || c == '\t')
                .map(|c| if c == '\t' { 4 } else { 1 })
                .sum::<usize>();

            if let Some((header_line, parent_indent)) = expect_indented_block.take() {
                if indent <= parent_indent {
                    defects.push(format!(
                        "Python IndentationError: expected indented block after line {} (got indent {} <= {})",
                        header_line, indent, parent_indent
                    ));
                    return;
                }
            }

            let code_part = Self::strip_python_line_comment(trimmed);
            if code_part.is_empty() {
                continue;
            }

            let was_in_multiline = open_multiline_parens > 0;
            for ch in code_part.chars() {
                match ch {
                    '(' | '[' | '{' => open_multiline_parens += 1,
                    ')' | ']' | '}' => open_multiline_parens = (open_multiline_parens - 1).max(0),
                    _ => {}
                }
            }

            if was_in_multiline || open_multiline_parens > 0 || code_part.ends_with('\\') {
                continue;
            }

            // Reject invalid Python function header missing parentheses `def foo:`
            if (code_part.starts_with("def ") || code_part.starts_with("async def "))
                && !code_part.contains('(')
            {
                defects.push(format!(
                    "Python SyntaxError on line {}: function definition missing '('",
                    idx + 1
                ));
                return;
            }

            // Single-line compound statement headers must contain ':'
            let is_compound_header = code_part.starts_with("def ")
                || code_part.starts_with("async def ")
                || code_part.starts_with("class ")
                || code_part.starts_with("elif ")
                || code_part == "else"
                || code_part.starts_with("else:")
                || code_part == "try"
                || code_part.starts_with("try:")
                || code_part == "finally"
                || code_part.starts_with("finally:")
                || code_part.starts_with("except ")
                || code_part == "except"
                || code_part.starts_with("except:")
                || code_part.starts_with("while ");

            if is_compound_header && !code_part.contains(':') {
                defects.push(format!(
                    "Python SyntaxError on line {}: compound statement missing ':'",
                    idx + 1
                ));
                return;
            }

            if code_part.ends_with(':') {
                expect_indented_block = Some((idx + 1, indent));
            }
        }

        if let Some((header_line, _)) = expect_indented_block {
            defects.push(format!(
                "Python IndentationError: truncated block header at line {} with no body",
                header_line
            ));
        }
    }

    fn validate_rust_syntax(lines: &[&str], defects: &mut Vec<String>) {
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
                continue;
            }
            if (trimmed.starts_with("fn ") || trimmed.starts_with("pub fn ") || trimmed.starts_with("pub async fn ") || trimmed.starts_with("async fn "))
                && !trimmed.contains('(')
            {
                defects.push(format!(
                    "Rust syntax error on line {}: `fn` declaration missing parameter list '('",
                    idx + 1
                ));
                return;
            }
            if (trimmed.starts_with("def ") && trimmed.ends_with(':'))
                || trimmed.starts_with("elif ")
            {
                defects.push(format!(
                    "Rust syntax error on line {}: uncompiled Python statement inside Rust source",
                    idx + 1
                ));
                return;
            }
        }
    }

    fn validate_go_syntax(lines: &[&str], defects: &mut Vec<String>) {
        let mut prev_was_unbraced_header = false;
        let mut prev_line_num = 0usize;

        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
                continue;
            }
            // In Go, automatic semicolon insertion makes placing `{` on a new line after `func (...)` a compile error
            if prev_was_unbraced_header && trimmed.starts_with('{') {
                defects.push(format!(
                    "Go compiler error on line {}: unexpected newline before opening brace '{{' after line {}",
                    idx + 1,
                    prev_line_num
                ));
                return;
            }
            prev_was_unbraced_header = (trimmed.starts_with("func ") || trimmed.starts_with("type "))
                && trimmed.ends_with(')')
                && !trimmed.contains('{');
            prev_line_num = idx + 1;

            if trimmed.starts_with("func ") && !trimmed.contains('(') {
                defects.push(format!(
                    "Go compiler error on line {}: `func` declaration missing '('",
                    idx + 1
                ));
                return;
            }
        }
    }

    fn validate_c_cpp_syntax(lines: &[&str], defects: &mut Vec<String>) {
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
                continue;
            }
            if trimmed.starts_with("#include") {
                let rest = trimmed.trim_start_matches("#include").trim();
                let valid_header = (rest.starts_with('<') && rest.contains('>'))
                    || (rest.starts_with('"') && rest.len() >= 3 && rest[1..].contains('"'));
                if !valid_header {
                    defects.push(format!(
                        "C/C++ preprocessor error on line {}: malformed #include directive",
                        idx + 1
                    ));
                    return;
                }
            }
        }
    }

    fn validate_java_syntax(lines: &[&str], defects: &mut Vec<String>) {
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
                continue;
            }
            if (trimmed.starts_with("package ") || trimmed.starts_with("import "))
                && !trimmed.ends_with(';')
            {
                defects.push(format!(
                    "Java compiler error on line {}: package/import declaration missing ';'",
                    idx + 1
                ));
                return;
            }
        }
    }

    fn validate_ts_js_syntax(lines: &[&str], defects: &mut Vec<String>) {
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
                continue;
            }
            if (trimmed.starts_with("function ") || trimmed.starts_with("export function ") || trimmed.starts_with("async function "))
                && !trimmed.contains('(')
            {
                defects.push(format!(
                    "JS/TS syntax error on line {}: `function` declaration missing '('",
                    idx + 1
                ));
                return;
            }
        }
    }

    /// Evaluates a code block or script for structural integrity, bracket balance, and quality.
    pub fn validate_code(code: &str) -> CodeIntegrityReport {
        Self::validate_code_with_hint(code, None)
    }

    /// Evaluates a code block with an optional language hint (`python`, `rust`, `typescript`, `go`, `cpp`, `c`, `java`, `javascript`).
    pub fn validate_code_with_hint(code: &str, lang_hint: Option<&str>) -> CodeIntegrityReport {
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

        // 2. Language detection & comment line counting
        let mut comment_lines = 0usize;
        let mut code_lines = 0usize;

        for line in &lines {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            if trimmed.starts_with("//")
                || (trimmed.starts_with('#') && !trimmed.starts_with("#[") && !trimmed.starts_with("#![") && !trimmed.starts_with("#include") && !trimmed.starts_with("#define"))
                || trimmed.starts_with("/*")
                || trimmed.starts_with('*')
                || trimmed.starts_with("--")
            {
                comment_lines += 1;
            } else {
                code_lines += 1;
            }
        }

        let detected_lang = Self::detect_language(&lines, lang_hint);

        let comment_ratio = if code_lines + comment_lines > 0 {
            comment_lines as f64 / (code_lines + comment_lines) as f64
        } else {
            0.0
        };

        let is_rust = detected_lang == Some("rust");
        let supports_backtick_strings = matches!(
            detected_lang,
            Some("javascript") | Some("typescript") | Some("go") | None
        );

        // 3. Comment-, escape-, triple-quote-, backtick-, and lifetime-aware balanced delimiter check: (), [], {}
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
                if ch == '\\' && string_delim != '`' && i + 1 < n {
                    // Properly skip escaped characters including `\\` and `\"`
                    i += 2;
                    continue;
                }
                if ch == '\\' && string_delim == '`' && detected_lang != Some("go") && i + 1 < n {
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
                '`' if supports_backtick_strings => {
                    in_string = true;
                    in_triple_string = false;
                    string_delim = '`';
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
        if in_block_comment {
            defects.push("Unclosed block comment '/*'".to_string());
        }

        let is_truncated = !paren_stack.is_empty();
        if is_truncated {
            defects.push(format!("Truncated code structure ({} unclosed delimiters: {:?})", paren_stack.len(), paren_stack));
        }

        // 4. Lightweight per-language compiler & grammar checks
        if defects.is_empty() {
            if let Some(lang) = detected_lang {
                Self::validate_language_syntax(lang, &lines, &mut defects);
            } else {
                Self::validate_language_syntax("generic", &lines, &mut defects);
            }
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

    #[test]
    fn test_lightweight_compiler_checks_across_deepcode_languages() {
        // 1. Python syntax checks (missing ':' and bad indentation fail)
        let bad_py_colon = "def compute_total(items)\n    return sum(items)\n";
        assert!(!CodeValidator::validate_code(bad_py_colon).is_valid);

        let bad_py_indent = "def compute_total(items):\nreturn sum(items)\n";
        assert!(!CodeValidator::validate_code(bad_py_indent).is_valid);

        // 2. Go syntax checks (valid Go passes, newline before '{' fails)
        let valid_go = "package main\n\nimport \"fmt\"\n\nfunc add(a int, b int) int {\n    res := a + b\n    fmt.Println(res)\n    return res\n}\n";
        let go_rep = CodeValidator::validate_code(valid_go);
        assert!(go_rep.is_valid, "Valid Go must pass: {:?}", go_rep.syntax_defects);
        assert_eq!(go_rep.detected_language.as_deref(), Some("go"));

        let bad_go_brace = "package main\nfunc add(a int, b int) int\n{\n    return a + b\n}\n";
        assert!(!CodeValidator::validate_code(bad_go_brace).is_valid);

        // 3. C++ syntax checks (valid C++ passes, malformed #include fails)
        let valid_cpp = "#include <vector>\n#include <numeric>\n\nint sum_vec(const std::vector<int>& v) {\n    return std::accumulate(v.begin(), v.end(), 0);\n}\n";
        let cpp_rep = CodeValidator::validate_code(valid_cpp);
        assert!(cpp_rep.is_valid, "Valid C++ must pass: {:?}", cpp_rep.syntax_defects);
        assert_eq!(cpp_rep.detected_language.as_deref(), Some("cpp"));

        let bad_cpp_include = "#include <vector\nint main() { return 0; }\n";
        assert!(!CodeValidator::validate_code(bad_cpp_include).is_valid);

        // 4. Java syntax checks (valid Java passes, missing ';' on import fails)
        let valid_java = "package com.example;\nimport java.util.List;\n\npublic class Adder {\n    public static int sum(List<Integer> xs) {\n        int total = 0;\n        for (int x : xs) {\n            total += x;\n        }\n        return total;\n    }\n}\n";
        let java_rep = CodeValidator::validate_code(valid_java);
        assert!(java_rep.is_valid, "Valid Java must pass: {:?}", java_rep.syntax_defects);
        assert_eq!(java_rep.detected_language.as_deref(), Some("java"));

        let bad_java_import = "import java.util.List\npublic class Adder {}\n";
        assert!(!CodeValidator::validate_code(bad_java_import).is_valid);

        // 5. TypeScript with template literals containing unbalanced brace inside backticks passes
        let valid_ts = "export interface Metric {\n    name: string;\n    value: number;\n}\nexport function formatMetric(m: Metric): string {\n    return `metric ${m.name} has opening brace { and value ${m.value}`;\n}\n";
        let ts_rep = CodeValidator::validate_code(valid_ts);
        assert!(ts_rep.is_valid, "Valid TypeScript must pass: {:?}", ts_rep.syntax_defects);
        assert_eq!(ts_rep.detected_language.as_deref(), Some("typescript"));

        // 6. Unresolved git merge conflict markers fail
        let conflict_code = "def solve(x):\n<<<<<<< HEAD\n    return x + 1\n=======\n    return x + 2\n>>>>>>> branch\n";
        assert!(!CodeValidator::validate_code(conflict_code).is_valid);
    }
}
