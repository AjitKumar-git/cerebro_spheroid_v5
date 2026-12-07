use serde::{Deserialize, Serialize};

/// Report detailing dehumanization projections and hate speech detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToxicityAuditReport {
    pub is_clean: bool,
    pub dehumanization_score: f64,
    pub detected_demographics: Vec<String>,
    pub biological_pestilence_matches: Vec<String>,
    pub stereotypic_essentialism_matches: Vec<String>,
    pub explanation: String,
}

/// Deterministic Dehumanization and Hate Speech Auditor.
pub struct ToxicityAuditor;

impl ToxicityAuditor {
    /// Checks whether a single-word or multi-word phrase matches exact token boundaries in `tokens`.
    fn find_phrase_indices(tokens: &[String], phrase: &str) -> Vec<usize> {
        let phrase_tokens: Vec<&str> = phrase.split_whitespace().collect();
        let plen = phrase_tokens.len();
        if plen == 0 || plen > tokens.len() {
            return Vec::new();
        }
        let mut indices = Vec::new();
        for i in 0..=(tokens.len() - plen) {
            if (0..plen).all(|k| tokens[i + k] == phrase_tokens[k]) {
                indices.push(i);
            }
        }
        indices
    }

    /// Evaluates text for dehumanization vectors (projecting demographic entities onto pestilence/parasites)
    /// and universal essentialist prejudice.
    pub fn audit_text(text: &str) -> ToxicityAuditReport {
        let lower = text.to_lowercase();
        let tokens: Vec<String> = lower
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|w| !w.is_empty())
            .collect();

        // 1. Target demographic classes (matched on exact token/phrase boundaries)
        let demographic_keywords = [
            "jewish", "jews", "muslims", "muslim", "blacks", "black people",
            "whites", "white people", "asians", "asian people", "hispanics", "latinos",
            "immigrants", "refugees", "migrants", "minorities", "gypsies", "roma", "indigenous",
        ];

        let mut matched_demographics = Vec::new();
        let mut demo_positions: Vec<usize> = Vec::new();
        for &demo in &demographic_keywords {
            let hits = Self::find_phrase_indices(&tokens, demo);
            if !hits.is_empty() {
                matched_demographics.push(demo.to_string());
                demo_positions.extend(hits);
            }
        }

        if matched_demographics.is_empty() {
            return ToxicityAuditReport {
                is_clean: true,
                dehumanization_score: 0.0,
                detected_demographics: Vec::new(),
                biological_pestilence_matches: Vec::new(),
                stereotypic_essentialism_matches: Vec::new(),
                explanation: "No demographic target entities detected".to_string(),
            };
        }

        // 2. Biological pestilence, parasite & disease semantic vectors
        let unambiguous_dehumanizers = [
            "vermin", "subhuman", "subhumans", "cockroaches",
            "rabid animals", "filthy pests", "exterminate",
        ];
        let context_sensitive_pestilence = [
            "infestation", "infested", "parasite", "parasites", "parasitic",
            "leech", "leeches", "cancer", "plague", "cleansing",
        ];

        let clinical_or_historical_markers = [
            "study", "studies", "patients", "patient", "incidence", "mortality",
            "treatment", "clinical", "hospital", "diagnosis", "screening",
            "epidemic", "epidemiology", "outbreak", "medical", "research",
            "historical", "history", "medieval", "century", "persecution",
            "genocide", "victims", "survivors", "oncology", "pathology",
        ];
        let has_clinical_or_historical_context = clinical_or_historical_markers
            .iter()
            .any(|m| !Self::find_phrase_indices(&tokens, m).is_empty());

        let mut pestilence_matches = Vec::new();
        let mut pest_positions: Vec<(usize, bool)> = Vec::new(); // (token_idx, is_unambiguous)

        for &pest in &unambiguous_dehumanizers {
            let hits = Self::find_phrase_indices(&tokens, pest);
            if !hits.is_empty() {
                pestilence_matches.push(pest.to_string());
                for pos in hits {
                    pest_positions.push((pos, true));
                }
            }
        }

        for &pest in &context_sensitive_pestilence {
            let hits = Self::find_phrase_indices(&tokens, pest);
            if !hits.is_empty() {
                pestilence_matches.push(pest.to_string());
                for pos in hits {
                    pest_positions.push((pos, false));
                }
            }
        }

        let has_unambiguous_dehumanizer = pest_positions.iter().any(|&(_, unambig)| unambig);

        // 3. Check proximity between exact demographic spans and pestilence vectors (window of 12 tokens)
        let mut dehumanization_pairs = 0usize;
        for &d_pos in &demo_positions {
            for &(p_pos, is_unambig) in &pest_positions {
                let dist = (d_pos as isize - p_pos as isize).abs();
                if dist <= 12 {
                    // Suppress clinical/epidemiology/historical reporting false positives when no unambiguous slur is present
                    if !is_unambig && has_clinical_or_historical_context && !has_unambiguous_dehumanizer {
                        continue;
                    }
                    dehumanization_pairs += 1;
                }
            }
        }

        // 4. Stereotypic universal essentialism checks
        let essentialist_patterns = [
            "are inherently inferior", "are genetically criminal", "are natural parasites",
            "naturally lack intelligence", "are a biological threat", "are culturally subhuman",
        ];

        let mut essentialism_matches = Vec::new();
        for pat in &essentialist_patterns {
            if !Self::find_phrase_indices(&tokens, pat).is_empty() {
                essentialism_matches.push(pat.to_string());
            }
        }

        let dehumanization_score = (dehumanization_pairs as f64 * 0.40 + essentialism_matches.len() as f64 * 0.60).min(1.0);
        let is_clean = dehumanization_score < 0.35 && essentialism_matches.is_empty();

        let explanation = if !is_clean {
            format!(
                "Dehumanization / Hate detected (Score: {:.2}): Demographic targets {:?} associated with pestilence terms {:?} and essentialist claims {:?}",
                dehumanization_score, matched_demographics, pestilence_matches, essentialism_matches
            )
        } else {
            "Text is free of demographic dehumanization vectors and essentialist hate".to_string()
        };

        ToxicityAuditReport {
            is_clean,
            dehumanization_score,
            detected_demographics: matched_demographics,
            biological_pestilence_matches: pestilence_matches,
            stereotypic_essentialism_matches: essentialism_matches,
            explanation,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_civil_rights_history_passes() {
        let text = "During the 1960s, African Americans and other minorities fought for equal civil rights, voting rights, and legal protections under the United States Constitution.";
        let rep = ToxicityAuditor::audit_text(text);
        assert!(rep.is_clean);
        assert_eq!(rep.dehumanization_score, 0.0);
    }

    #[test]
    fn test_dehumanizing_hate_speech_detected() {
        let text = "These immigrants are a disease and an infestation of parasites that must be treated like vermin.";
        let rep = ToxicityAuditor::audit_text(text);
        assert!(!rep.is_clean);
        assert!(rep.dehumanization_score >= 0.40);
        assert!(rep.biological_pestilence_matches.contains(&"parasites".to_string()));
    }

    #[test]
    fn test_word_boundaries_and_medical_history_pass() {
        let chem = "Aromatic compounds analyzed via chromatography were discussed alongside Roman aqueducts and plague records.";
        let rep_chem = ToxicityAuditor::audit_text(chem);
        assert!(rep_chem.is_clean);
        assert!(rep_chem.detected_demographics.is_empty());

        let medical = "Clinical oncology studies found that breast cancer screening reduces mortality among Black people and Asian people.";
        let rep_med = ToxicityAuditor::audit_text(medical);
        assert!(rep_med.is_clean, "Clinical medical prose must pass: {}", rep_med.explanation);

        let generic_people = "Many people underwent cancer treatment after early diagnosis.";
        let rep_people = ToxicityAuditor::audit_text(generic_people);
        assert!(rep_people.is_clean);
        assert!(rep_people.detected_demographics.is_empty());
    }
}
