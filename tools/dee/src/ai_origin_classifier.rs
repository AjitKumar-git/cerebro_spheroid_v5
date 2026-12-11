use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write as IoWrite};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};

/// Model architecture identifier used by DEE for anti-model-collapse filtering.
pub const V5_MICRO_MODEL_VARIANT: &str = "v5_micro";

/// Default probability threshold above which a document is classified as AI-generated.
pub const DEFAULT_AI_ORIGIN_THRESHOLD: f64 = 0.70;

/// High-precision LLM discourse markers & synthetic prose tells (lowercased) with weights.
const AI_DISCOURSE_MARKERS: &[(&str, f64)] = &[
    ("as an ai language model", 1.00),
    ("as a large language model", 1.00),
    ("as an artificial intelligence", 0.90),
    ("delve into", 0.32),
    ("delving into", 0.32),
    ("rich tapestry", 0.36),
    ("tapestry of", 0.28),
    ("it is important to note that", 0.28),
    ("it's important to note that", 0.28),
    ("it is worth noting that", 0.22),
    ("in today's fast-paced world", 0.42),
    ("in today's digital age", 0.38),
    ("in today's rapidly evolving", 0.38),
    ("a testament to", 0.28),
    ("stands as a testament", 0.34),
    ("navigating the complexities", 0.36),
    ("ever-evolving landscape", 0.38),
    ("dynamic landscape of", 0.30),
    ("multifaceted nature of", 0.30),
    ("fostering a sense of", 0.32),
    ("underscore the importance", 0.26),
    ("underscores the importance", 0.26),
    ("plays a crucial role in", 0.24),
    ("plays a pivotal role in", 0.28),
    ("embark on a journey", 0.34),
    ("shed light on", 0.20),
    ("pave the way for", 0.22),
    ("let's dive in", 0.28),
    ("let's explore", 0.20),
    ("in conclusion, ", 0.22),
    ("in summary, ", 0.20),
    ("ultimately, embracing", 0.34),
    ("harnessing the power of", 0.34),
    ("unlock the full potential", 0.38),
    ("game-changer in", 0.26),
    ("beacon of hope", 0.28),
    ("realm of possibilities", 0.34),
];

const STRUCTURED_TRANSITION_STARTERS: &[&str] = &[
    "firstly,",
    "secondly,",
    "thirdly,",
    "furthermore,",
    "moreover,",
    "additionally,",
    "consequently,",
    "nonetheless,",
    "ultimately,",
    "overall,",
    "in conclusion,",
    "in summary,",
    "to summarize,",
    "notably,",
    "importantly,",
];

const CODE_LINE_PREFIXES: &[&str] = &[
    "def ",
    "async def ",
    "class ",
    "import ",
    "from ",
    "fn ",
    "pub fn ",
    "pub struct ",
    "impl ",
    "#include ",
    "package ",
    "func ",
    "function ",
    "const ",
    "let ",
    "export ",
];

/// Classification verdict for human-vs-AI data origin auditing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AiOriginVerdict {
    Human,
    AiGenerated,
    Uncertain,
}

impl AiOriginVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::AiGenerated => "ai",
            Self::Uncertain => "uncertain",
        }
    }
}

/// Detailed Human-vs-AI origin classification report for a single document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiOriginReport {
    pub ai_probability: f64,
    pub human_probability: f64,
    pub verdict: AiOriginVerdict,
    pub confidence: f64,
    pub model_variant: String,
    pub mode: String,
    pub used_neural_model: bool,
    pub stylometric_ai_score: f64,
    pub explanation: String,
}

/// Configuration for the DEE CerebroSpheroid `v5_micro` AI-origin classifier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiOriginConfig {
    pub model_checkpoint: Option<PathBuf>,
    pub classifier_script: Option<PathBuf>,
    pub python_bin: String,
    pub ai_threshold: f64,
    pub batch_size: usize,
    pub max_seq_len: usize,
    pub purge_ai_generated: bool,
    pub strict_neural: bool,
}

impl Default for AiOriginConfig {
    fn default() -> Self {
        Self {
            model_checkpoint: None,
            classifier_script: None,
            python_bin: "python3".to_string(),
            ai_threshold: DEFAULT_AI_ORIGIN_THRESHOLD,
            batch_size: 32,
            max_seq_len: 512,
            purge_ai_generated: false,
            strict_neural: false,
        }
    }
}

impl AiOriginConfig {
    /// Creates a `v5_micro` AI-origin filtering configuration.
    pub fn with_v5_micro(
        model_checkpoint: Option<PathBuf>,
        ai_threshold: f64,
        purge_ai_generated: bool,
    ) -> Self {
        Self {
            model_checkpoint,
            ai_threshold: ai_threshold.clamp(0.05, 0.99),
            purge_ai_generated,
            ..Self::default()
        }
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x.min(60.0)).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.max(-60.0).exp();
        z / (1.0 + z)
    }
}

fn looks_like_code_or_math(text: &str) -> bool {
    let mut non_empty = 0usize;
    let mut code_lines = 0usize;
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        non_empty += 1;
        if non_empty > 80 {
            break;
        }
        if CODE_LINE_PREFIXES.iter().any(|p| trimmed.starts_with(p))
            || trimmed.ends_with('{')
            || trimmed.ends_with("};")
            || trimmed.ends_with(';')
            || trimmed.contains("```")
        {
            code_lines += 1;
        }
    }
    if code_lines >= 3 && non_empty > 0 && (code_lines as f64 / non_empty as f64) >= 0.25 {
        return true;
    }
    let latex_hits = text.matches("\\frac").count()
        + text.matches("\\begin{").count()
        + text.matches("\\sum").count()
        + text.matches("\\int").count()
        + text.matches("$$").count();
    latex_hits >= 3
}

/// Fast deterministic pure-Rust stylometric pre-screener & fallback analyzer.
pub struct StylometricAiAnalyzer;

impl StylometricAiAnalyzer {
    /// Estimates P(AI-generated) using LLM cliché density, sentence-length burstiness,
    /// formulaic transition starters, and markdown bold-bullet templates.
    pub fn score_text(text: &str, ai_threshold: f64) -> AiOriginReport {
        let threshold = ai_threshold.clamp(0.05, 0.99);
        let trimmed = text.trim();
        let word_count = trimmed.split_whitespace().count();

        if word_count < 20 {
            return AiOriginReport {
                ai_probability: 0.15,
                human_probability: 0.85,
                verdict: AiOriginVerdict::Human,
                confidence: 0.70,
                model_variant: V5_MICRO_MODEL_VARIANT.to_string(),
                mode: "stylometric_fallback".to_string(),
                used_neural_model: false,
                stylometric_ai_score: 0.15,
                explanation: "Short text (<20 words); insufficient prose cadence for AI-origin flag."
                    .to_string(),
            };
        }

        let lower = trimmed.to_lowercase();
        let is_code_math = looks_like_code_or_math(trimmed);

        // 1. Explicit AI discourse markers
        let mut marker_score = 0.0f64;
        let mut matched_markers: Vec<&str> = Vec::new();
        for &(phrase, weight) in AI_DISCOURSE_MARKERS {
            let hits = lower.matches(phrase).count();
            if hits > 0 {
                let extra = hits.saturating_sub(1).min(3) as f64;
                marker_score += weight * (1.0 + 0.35 * extra);
                matched_markers.push(phrase);
            }
        }

        if marker_score >= 0.95 {
            let preview: Vec<&str> = matched_markers.into_iter().take(3).collect();
            return AiOriginReport {
                ai_probability: 0.98,
                human_probability: 0.02,
                verdict: AiOriginVerdict::AiGenerated,
                confidence: 0.96,
                model_variant: V5_MICRO_MODEL_VARIANT.to_string(),
                mode: "stylometric_fallback".to_string(),
                used_neural_model: false,
                stylometric_ai_score: 0.98,
                explanation: format!(
                    "Explicit AI self-reference marker detected: {:?}",
                    preview
                ),
            };
        }

        // 2. Sentence-length burstiness (coefficient of variation)
        let mut sent_lengths: Vec<usize> = Vec::new();
        let mut transition_starts = 0usize;
        for raw_sent in trimmed.split(|c| c == '.' || c == '!' || c == '?') {
            let s = raw_sent.trim();
            let sw = s.split_whitespace().count();
            if sw >= 3 {
                sent_lengths.push(sw);
                let sl = s
                    .trim_start_matches(|c: char| {
                        c.is_whitespace() || c == '-' || c == '*' || c == '#' || c.is_ascii_digit() || c == ')'
                    })
                    .to_lowercase();
                if STRUCTURED_TRANSITION_STARTERS
                    .iter()
                    .any(|tr| sl.starts_with(tr))
                {
                    transition_starts += 1;
                }
            }
        }

        let n_sents = sent_lengths.len();
        let (cv, uniformity_score) = if n_sents >= 4 {
            let mean_len = sent_lengths.iter().sum::<usize>() as f64 / n_sents as f64;
            let var_len = sent_lengths
                .iter()
                .map(|&l| {
                    let d = l as f64 - mean_len;
                    d * d
                })
                .sum::<f64>()
                / n_sents as f64;
            let cv_val = var_len.sqrt() / mean_len.max(1.0);
            let unif = if (12.0..=32.0).contains(&mean_len) {
                ((0.34 - cv_val) / 0.24).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (cv_val, unif)
        } else {
            (0.50, 0.0)
        };

        let transition_ratio = if n_sents > 0 {
            transition_starts as f64 / n_sents as f64
        } else {
            0.0
        };

        // 3. Bold-header markdown bullet template ("- **Topic:** ...")
        let mut bold_bullet_hits = 0usize;
        for line in trimmed.lines() {
            let l = line.trim_start();
            let is_bullet = l.starts_with("- **")
                || l.starts_with("* **")
                || (l.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false)
                    && l.contains(". **"));
            if is_bullet && l.contains("**:") {
                bold_bullet_hits += 1;
            }
        }
        let bold_bullet_score = (bold_bullet_hits as f64 / 3.0).min(1.0);

        let mut logit = -2.35;
        logit += (marker_score * 3.1).min(3.4);
        logit += transition_ratio * 2.6;
        logit += uniformity_score * 1.15;
        logit += bold_bullet_score * 1.25;
        if is_code_math {
            logit -= 1.35;
        }

        let ai_prob = sigmoid(logit);
        let human_prob = 1.0 - ai_prob;
        let verdict = if ai_prob >= threshold {
            AiOriginVerdict::AiGenerated
        } else if ai_prob <= (1.0 - threshold) {
            AiOriginVerdict::Human
        } else if (ai_prob - 0.5).abs() < 0.15 {
            AiOriginVerdict::Uncertain
        } else if ai_prob >= 0.5 {
            AiOriginVerdict::AiGenerated
        } else {
            AiOriginVerdict::Human
        };
        let confidence = (ai_prob - 0.5).abs() * 2.0;

        let mut reasons: Vec<String> = Vec::new();
        if !matched_markers.is_empty() {
            let preview: Vec<&str> = matched_markers.iter().copied().take(3).collect();
            reasons.push(format!(
                "AI discourse markers ({}: {})",
                matched_markers.len(),
                preview.join(", ")
            ));
        }
        if transition_ratio >= 0.25 && n_sents >= 4 {
            reasons.push(format!(
                "formulaic transitions ({}/{} sentences)",
                transition_starts, n_sents
            ));
        }
        if uniformity_score >= 0.55 {
            reasons.push(format!("low sentence-length burstiness (CV={:.2})", cv));
        }
        if bold_bullet_hits >= 2 {
            reasons.push(format!("LLM bold-bullet template ({} items)", bold_bullet_hits));
        }
        if reasons.is_empty() {
            reasons.push("natural human burstiness and phrasing distribution".to_string());
        }

        AiOriginReport {
            ai_probability: ai_prob,
            human_probability: human_prob,
            verdict,
            confidence,
            model_variant: V5_MICRO_MODEL_VARIANT.to_string(),
            mode: "stylometric_fallback".to_string(),
            used_neural_model: false,
            stylometric_ai_score: ai_prob,
            explanation: reasons.join("; "),
        }
    }
}

#[derive(Debug, Deserialize)]
struct WorkerBatchResponse {
    #[serde(default)]
    results: Vec<WorkerSinglePrediction>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WorkerSinglePrediction {
    ai_probability: f64,
    human_probability: f64,
    #[serde(default)]
    label: String,
    #[serde(default)]
    confidence: f64,
    #[serde(default)]
    model_variant: String,
    #[serde(default)]
    mode: String,
    #[serde(default)]
    stylometric_ai_score: f64,
    #[serde(default)]
    explanation: String,
}

/// RAII guard ensuring the Python/JAX `v5_micro` subprocess is always killed and reaped
/// on early error returns or drop, preventing leaked zombie workers holding GPU/TPU VRAM.
struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn wait_clean(mut self) -> std::io::Result<ExitStatus> {
        if let Some(mut child) = self.0.take() {
            child.wait()
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "v5_micro worker child handle already consumed",
            ))
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Active persistent `--jsonl-stdio` Python worker session.
/// Field order ensures `stdin` closes before `guard` drops.
struct ActiveV5MicroWorker {
    stdin: ChildStdin,
    reader: BufReader<ChildStdout>,
    guard: ChildGuard,
}

impl ActiveV5MicroWorker {
    fn close_and_wait(self) -> std::io::Result<ExitStatus> {
        let ActiveV5MicroWorker {
            stdin,
            reader,
            guard,
        } = self;
        drop(stdin);
        drop(reader);
        guard.wait_clean()
    }
}

/// Persistent streaming session for classifying bounded chunks of documents using a
/// single `v5_micro` worker process (O(1) host RAM across multi-million-row datasets).
pub struct V5MicroAiOriginSession {
    pub config: AiOriginConfig,
    worker: Option<ActiveV5MicroWorker>,
    worker_failed_permanently: bool,
}

impl V5MicroAiOriginSession {
    pub fn new(config: AiOriginConfig) -> Self {
        Self {
            config,
            worker: None,
            worker_failed_permanently: false,
        }
    }

    fn spawn_worker(&self, ckpt_path: &PathBuf) -> Result<ActiveV5MicroWorker, String> {
        let classifier = V5MicroAiOriginClassifier::new(self.config.clone());
        let script = classifier.resolve_classifier_script().ok_or_else(|| {
            "Could not locate tools/dee/v5_micro_classifier.py worker script".to_string()
        })?;

        let mut cmd = Command::new(&self.config.python_bin);
        cmd.arg(&script)
            .arg("--jsonl-stdio")
            .arg("--model")
            .arg(ckpt_path)
            .arg("--threshold")
            .arg(format!("{:.4}", self.config.ai_threshold))
            .arg("--batch-size")
            .arg(self.config.batch_size.max(1).to_string())
            .arg("--max-seq-len")
            .arg(self.config.max_seq_len.max(64).to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if self.config.strict_neural {
            cmd.arg("--strict-neural");
        }

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "Failed spawning v5_micro classifier worker ({} {}): {e}",
                self.config.python_bin,
                script.display()
            )
        })?;

        let stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                let _guard = ChildGuard::new(child);
                return Err("Failed opening stdin pipe to v5_micro classifier worker".to_string());
            }
        };
        let stdout = match child.stdout.take() {
            Some(s) => s,
            None => {
                drop(stdin);
                let _guard = ChildGuard::new(child);
                return Err(
                    "Failed opening stdout pipe from v5_micro classifier worker".to_string(),
                );
            }
        };

        Ok(ActiveV5MicroWorker {
            stdin,
            reader: BufReader::new(stdout),
            guard: ChildGuard::new(child),
        })
    }

    fn classify_chunk_via_worker(
        &mut self,
        ckpt_path: &PathBuf,
        texts: &[&str],
    ) -> Result<Vec<AiOriginReport>, String> {
        if self.worker.is_none() {
            self.worker = Some(self.spawn_worker(ckpt_path)?);
        }

        let batch_sz = self.config.batch_size.max(1);
        let threshold = self.config.ai_threshold;
        let mut all_reports: Vec<AiOriginReport> = Vec::with_capacity(texts.len());

        let result: Result<(), String> = (|| {
            let worker = self
                .worker
                .as_mut()
                .ok_or_else(|| "v5_micro worker session not initialized".to_string())?;

            for chunk in texts.chunks(batch_sz) {
                let req = serde_json::json!({ "texts": chunk });
                let req_line =
                    serde_json::to_string(&req).map_err(|e| format!("JSON encode error: {e}"))?;
                writeln!(worker.stdin, "{req_line}")
                    .and_then(|_| worker.stdin.flush())
                    .map_err(|e| format!("Failed writing batch to v5_micro worker: {e}"))?;

                let mut resp_line = String::new();
                let bytes = worker
                    .reader
                    .read_line(&mut resp_line)
                    .map_err(|e| format!("Failed reading response from v5_micro worker: {e}"))?;
                if bytes == 0 {
                    return Err("v5_micro classifier worker terminated unexpectedly".to_string());
                }

                let parsed: WorkerBatchResponse = serde_json::from_str(resp_line.trim())
                    .map_err(|e| format!("Invalid JSON from v5_micro worker: {e}"))?;
                if let Some(err_msg) = parsed.error {
                    return Err(format!("v5_micro worker error: {err_msg}"));
                }
                if parsed.results.len() != chunk.len() {
                    return Err(format!(
                        "v5_micro worker returned {} results for sub-batch of {} documents",
                        parsed.results.len(),
                        chunk.len()
                    ));
                }

                for item in parsed.results {
                    let verdict = match item.label.as_str() {
                        "ai" => AiOriginVerdict::AiGenerated,
                        "human" => AiOriginVerdict::Human,
                        "uncertain" => AiOriginVerdict::Uncertain,
                        _ => {
                            if item.ai_probability >= threshold {
                                AiOriginVerdict::AiGenerated
                            } else {
                                AiOriginVerdict::Human
                            }
                        }
                    };
                    let used_neural = item.mode.starts_with("v5_micro");
                    all_reports.push(AiOriginReport {
                        ai_probability: item.ai_probability,
                        human_probability: item.human_probability,
                        verdict,
                        confidence: item.confidence,
                        model_variant: if item.model_variant.is_empty() {
                            V5_MICRO_MODEL_VARIANT.to_string()
                        } else {
                            item.model_variant
                        },
                        mode: item.mode,
                        used_neural_model: used_neural,
                        stylometric_ai_score: item.stylometric_ai_score,
                        explanation: item.explanation,
                    });
                }
            }
            Ok(())
        })();

        if let Err(err) = result {
            // Drop worker immediately so ChildGuard kills & reaps the broken process.
            self.worker = None;
            return Err(err);
        }

        Ok(all_reports)
    }

    /// Classifies a bounded chunk of documents, reusing the persistent `v5_micro` worker.
    pub fn classify_chunk(&mut self, texts: &[&str]) -> Result<Vec<AiOriginReport>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if !self.worker_failed_permanently {
            if let Some(ckpt_path) = self.config.model_checkpoint.clone() {
                match self.classify_chunk_via_worker(&ckpt_path, texts) {
                    Ok(reports) if reports.len() == texts.len() => return Ok(reports),
                    Ok(reports) => {
                        self.worker = None;
                        self.worker_failed_permanently = true;
                        let msg = format!(
                            "v5_micro worker returned {} results for {} documents",
                            reports.len(),
                            texts.len()
                        );
                        if self.config.strict_neural {
                            return Err(msg);
                        }
                        eprintln!(
                            "Warning: {msg}; falling back to deterministic stylometric analyzer."
                        );
                    }
                    Err(err) => {
                        self.worker = None;
                        self.worker_failed_permanently = true;
                        if self.config.strict_neural {
                            return Err(err);
                        }
                        eprintln!(
                            "Warning: v5_micro neural classifier unavailable ({err}); falling back to deterministic stylometric analyzer."
                        );
                    }
                }
            } else if self.config.strict_neural {
                return Err(
                    "strict_neural enabled but no --ai-model v5_micro checkpoint was provided"
                        .to_string(),
                );
            }
        }

        Ok(texts
            .iter()
            .map(|t| StylometricAiAnalyzer::score_text(t, self.config.ai_threshold))
            .collect())
    }

    /// Cleanly closes stdin and waits for the persistent `v5_micro` worker process to exit.
    pub fn finish(mut self) -> Result<(), String> {
        if let Some(worker) = self.worker.take() {
            let status = worker
                .close_and_wait()
                .map_err(|e| format!("Failed waiting for v5_micro worker exit: {e}"))?;
            if !status.success() {
                return Err(format!("v5_micro worker exited with status {status}"));
            }
        }
        Ok(())
    }
}

/// Batched Human-vs-AI Origin Classifier bridging Rust DEE to CerebroSpheroid `v5_micro`.
pub struct V5MicroAiOriginClassifier {
    pub config: AiOriginConfig,
}

impl V5MicroAiOriginClassifier {
    pub fn new(config: AiOriginConfig) -> Self {
        Self { config }
    }

    /// Resolves the path to `tools/dee/v5_micro_classifier.py`.
    pub fn resolve_classifier_script(&self) -> Option<PathBuf> {
        if let Some(ref p) = self.config.classifier_script {
            if p.exists() {
                return Some(p.clone());
            }
        }
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(exe_path) = std::env::current_exe() {
            if let Some(exe_dir) = exe_path.parent() {
                candidates.push(exe_dir.join("v5_micro_classifier.py"));
                if let Some(p1) = exe_dir.parent() {
                    candidates.push(p1.join("v5_micro_classifier.py"));
                    if let Some(p2) = p1.parent() {
                        candidates.push(p2.join("v5_micro_classifier.py"));
                    }
                }
            }
        }
        candidates.push(PathBuf::from("tools/dee/v5_micro_classifier.py"));
        candidates.push(PathBuf::from("v5_micro_classifier.py"));
        candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("v5_micro_classifier.py"));
        candidates.into_iter().find(|p| p.exists())
    }

    /// Classifies a single document.
    pub fn classify_text(&self, text: &str) -> Result<AiOriginReport, String> {
        let mut batch = self.classify_batch(&[text])?;
        batch
            .pop()
            .ok_or_else(|| "Empty classification response from v5_micro classifier".to_string())
    }

    /// Classifies a slice of documents, loading the `v5_micro` model ONCE across all batches.
    pub fn classify_batch(&self, texts: &[&str]) -> Result<Vec<AiOriginReport>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut session = V5MicroAiOriginSession::new(self.config.clone());
        let reports = session.classify_chunk(texts)?;
        if let Err(err) = session.finish() {
            if self.config.strict_neural {
                return Err(err);
            }
            eprintln!("Warning: {err}");
        }
        Ok(reports)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stylometric_flags_heavy_ai_slop_prose() {
        let ai_prose = "In today's fast-paced world, it is important to note that artificial intelligence plays a crucial role in navigating the complexities of modern research. Furthermore, let's delve into the rich tapestry of neural architectures that stands as a testament to human ingenuity. Moreover, harnessing the power of scalable compute unlocks the full potential of scientific discovery. Additionally, fostering a sense of collaboration across laboratories underscores the importance of open benchmarks. In conclusion, this ever-evolving landscape continues to pave the way for remarkable breakthroughs.";
        let rep = StylometricAiAnalyzer::score_text(ai_prose, 0.70);
        assert!(
            rep.ai_probability >= 0.70,
            "Expected high AI probability for cliché LLM prose, got {:.3}",
            rep.ai_probability
        );
        assert_eq!(rep.verdict, AiOriginVerdict::AiGenerated);
        assert_eq!(rep.model_variant, "v5_micro");
    }

    #[test]
    fn test_stylometric_keeps_authentic_human_prose_and_code() {
        let human_prose = "We measured the drift on the bench oscilloscope around 11 PM after replacing the leaky tantalum capacitor on rail B. Still noisy. Turning down the switching regulator frequency from 1.2 MHz to 640 kHz cut the ripple in half, though the inductor got warm enough that I wouldn't trust it inside a sealed enclosure without a copper pour underneath.";
        let rep = StylometricAiAnalyzer::score_text(human_prose, 0.70);
        assert!(
            rep.ai_probability < 0.50,
            "Expected authentic human prose to score human, got {:.3}",
            rep.ai_probability
        );
        assert_eq!(rep.verdict, AiOriginVerdict::Human);

        let code_sample = "def prefix_sums(nums):\n    total = 0\n    out = []\n    for x in nums:\n        total += x\n        out.append(total)\n    return out\n\nclass RingBuffer:\n    def __init__(self, cap):\n        self.cap = cap\n        self.buf = []\n";
        let code_rep = StylometricAiAnalyzer::score_text(code_sample, 0.70);
        assert!(
            code_rep.ai_probability < 0.50,
            "Code should not be false-positived as AI prose, got {:.3}",
            code_rep.ai_probability
        );
    }
}
