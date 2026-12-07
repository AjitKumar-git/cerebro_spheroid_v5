use serde::{Deserialize, Serialize};

/// Result of mathematical & formula integrity validation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MathIntegrityReport {
    pub is_valid: bool,
    pub inline_math_blocks: usize,
    pub display_math_blocks: usize,
    pub syntax_errors_count: usize,
    pub ocr_garbage_ratio: f64,
    pub defect_explanations: Vec<String>,
}

/// Fast deterministic symbolic mathematical syntax and formula consistency validator.
pub struct MathValidator;

impl MathValidator {
    /// Returns true if a `$` at `bytes[i]` starts a currency amount such as `$50`, `$1,200.50`, or `$5M`.
    fn is_currency_dollar(bytes: &[u8], i: usize) -> bool {
        let len = bytes.len();
        if i + 1 >= len || !bytes[i + 1].is_ascii_digit() {
            return false;
        }
        // Scan numeric amount: digits, commas, decimal points
        let mut j = i + 1;
        while j < len && (bytes[j].is_ascii_digit() || bytes[j] == b',' || bytes[j] == b'.') {
            j += 1;
        }
        // Optional currency magnitude/percentage suffix (e.g. $5M, $1.2B, $10K)
        if j < len && matches!(bytes[j], b'k' | b'K' | b'm' | b'M' | b'b' | b'B' | b't' | b'T' | b'%') {
            j += 1;
        }
        // If immediately followed by closing '$', treat as inline math like `$100$`
        if j < len && bytes[j] == b'$' {
            return false;
        }
        // Must end at EOF, whitespace, or non-math punctuation
        if j == len {
            return true;
        }
        let next = bytes[j];
        next.is_ascii_whitespace()
            || matches!(
                next,
                b',' | b'.' | b';' | b':' | b')' | b']' | b'!' | b'?' | b'/' | b'-' | b'"' | b'\''
            )
    }

    /// Validates LaTeX mathematical delimiter balance, environment scopes, and filters OCR math junk.
    pub fn validate_math_text(text: &str) -> MathIntegrityReport {
        let mut defects = Vec::new();
        let bytes = text.as_bytes();
        let len = bytes.len();

        let mut inline_count = 0usize;
        let mut display_count = 0usize;
        let mut has_latex_env = false;
        let mut in_single_dollar = false;
        let mut in_double_dollar = false;
        let mut in_fenced_code = false;

        let mut i = 0;
        while i < len {
            // Skip Markdown fenced code blocks (``` ... ```) so shell variables / regexes are not treated as LaTeX
            if bytes[i] == b'`' && i + 2 < len && bytes[i + 1] == b'`' && bytes[i + 2] == b'`' {
                in_fenced_code = !in_fenced_code;
                i += 3;
                continue;
            }
            if in_fenced_code {
                i += 1;
                continue;
            }

            // Escaped dollar: \$ -> skip
            if bytes[i] == b'\\' && i + 1 < len && bytes[i + 1] == b'$' {
                i += 2;
                continue;
            }

            // Double dollar: $$
            if bytes[i] == b'$' && i + 1 < len && bytes[i + 1] == b'$' {
                if in_single_dollar {
                    defects.push("Encountered '$$' inside unclosed inline '$' block".to_string());
                }
                if in_double_dollar {
                    in_double_dollar = false;
                } else {
                    in_double_dollar = true;
                    display_count += 1;
                }
                i += 2;
                continue;
            }

            // Single dollar: $
            if bytes[i] == b'$' {
                if !in_double_dollar {
                    if in_single_dollar {
                        in_single_dollar = false;
                    } else if !Self::is_currency_dollar(bytes, i) {
                        in_single_dollar = true;
                        inline_count += 1;
                    }
                }
                i += 1;
                continue;
            }

            // Environment begin / end check
            if bytes[i] == b'\\' && text[i..].starts_with("\\begin{") {
                has_latex_env = true;
                if let Some(close_brace) = text[i..].find('}') {
                    let env_name = &text[i + 7..i + close_brace];
                    let end_tag = format!("\\end{{{}}}", env_name);
                    if !text[i + close_brace..].contains(&end_tag) {
                        defects.push(format!("Unclosed LaTeX environment '\\begin{{{}}}'", env_name));
                    }
                }
            }

            i += 1;
        }

        if in_single_dollar {
            defects.push("Unclosed inline LaTeX math block '$'".to_string());
        }
        if in_double_dollar {
            defects.push("Unclosed display LaTeX math block '$$'".to_string());
        }

        // Curly-brace balance check: only run when document contains LaTeX math constructs,
        // skipping fenced code blocks and escaped braces (\{ and \}).
        let has_latex_math = inline_count > 0
            || display_count > 0
            || has_latex_env
            || text.contains("\\frac{")
            || text.contains("\\sqrt{")
            || text.contains("\\[");

        if has_latex_math {
            let mut brace_depth = 0i32;
            let mut in_fence = false;
            let mut j = 0;
            while j < len {
                if bytes[j] == b'`' && j + 2 < len && bytes[j + 1] == b'`' && bytes[j + 2] == b'`' {
                    in_fence = !in_fence;
                    j += 3;
                    continue;
                }
                if in_fence {
                    j += 1;
                    continue;
                }
                if bytes[j] == b'\\' && j + 1 < len && (bytes[j + 1] == b'{' || bytes[j + 1] == b'}' || bytes[j + 1] == b'\\') {
                    j += 2;
                    continue;
                }
                if bytes[j] == b'{' {
                    brace_depth += 1;
                } else if bytes[j] == b'}' {
                    brace_depth -= 1;
                    if brace_depth < 0 {
                        defects.push("Unexpected closing brace '}' without opening '{'".to_string());
                        break;
                    }
                }
                j += 1;
            }
            if brace_depth > 0 {
                defects.push(format!("{} unclosed curly braces '{{' in text", brace_depth));
            }
        }

        // OCR Math Garbage Filter (detect isolated broken unicode math operator strings)
        let ocr_symbols = [
            '±', '÷', '˜', '¬', '‰', '·', '√', '∝', '∞', '∟', '∠', '∣', '∥', '∬', '∭', '∮',
        ];
        let total_chars = text.chars().count().max(1);
        let ocr_sym_count = text.chars().filter(|c| ocr_symbols.contains(c)).count();
        let ocr_ratio = ocr_sym_count as f64 / total_chars as f64;

        if ocr_ratio > 0.04 && total_chars > 50 {
            defects.push(format!("Excessive isolated OCR math symbol density ({:.1}%)", ocr_ratio * 100.0));
        }

        let is_valid = defects.is_empty();

        MathIntegrityReport {
            is_valid,
            inline_math_blocks: inline_count,
            display_math_blocks: display_count,
            syntax_errors_count: defects.len(),
            ocr_garbage_ratio: ocr_ratio,
            defect_explanations: defects,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_math_equations_pass() {
        let valid_text = "The relativistic energy equation is given by $E = mc^2$, where $c$ is the speed of light. In tensor form: $$\\mathcal{L} = \\frac{1}{2} \\partial_\\mu \\phi \\partial^\\mu \\phi - V(\\phi)$$";
        let report = MathValidator::validate_math_text(valid_text);
        assert!(report.is_valid, "Expected valid math to pass: {:?}", report.defect_explanations);
        assert_eq!(report.inline_math_blocks, 2);
        assert_eq!(report.display_math_blocks, 1);
    }

    #[test]
    fn test_unclosed_math_detected() {
        let broken = "Here is an unclosed formula $E = mc^2 and some text without closing dollar.";
        let report = MathValidator::validate_math_text(broken);
        assert!(!report.is_valid);
        assert!(report.defect_explanations.iter().any(|d| d.contains("Unclosed inline")));
    }

    #[test]
    fn test_currency_amounts_do_not_trigger_unclosed_math() {
        let finance = "The annual license costs $50 for students, $1,200.50 for labs, and raised $5M in seed funding.";
        let report = MathValidator::validate_math_text(finance);
        assert!(report.is_valid, "Currency prose must pass: {:?}", report.defect_explanations);
        assert_eq!(report.inline_math_blocks, 0);
    }

    #[test]
    fn test_escaped_latex_braces_and_code_fences_pass() {
        let text = "Define the set $S = \\{ x \\in \\mathbb{R} \\mid x > 0 \\}$.\n```bash\necho $HOME\n```";
        let report = MathValidator::validate_math_text(text);
        assert!(report.is_valid, "Escaped braces and fenced shell vars must pass: {:?}", report.defect_explanations);
    }
}
