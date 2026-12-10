use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Fast 64-bit FNV-1a hash for string tokens.
#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Disjoint-Set Union (Union-Find) for connected component clustering.
pub struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<usize>,
}

impl DisjointSet {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    pub fn find(&mut self, i: usize) -> usize {
        let mut root = i;
        while root != self.parent[root] {
            root = self.parent[root];
        }
        let mut curr = i;
        while curr != root {
            let next = self.parent[curr];
            self.parent[curr] = root;
            curr = next;
        }
        root
    }

    pub fn union(&mut self, i: usize, j: usize) -> bool {
        let root_i = self.find(i);
        let root_j = self.find(j);
        if root_i == root_j {
            return false;
        }
        if self.rank[root_i] < self.rank[root_j] {
            self.parent[root_i] = root_j;
        } else if self.rank[root_i] > self.rank[root_j] {
            self.parent[root_j] = root_i;
        } else {
            self.parent[root_j] = root_i;
            self.rank[root_i] += 1;
        }
        true
    }
}

fn default_max_bucket_size() -> usize {
    256
}

fn default_max_persistent_signatures() -> usize {
    250_000
}

/// Persistent cross-batch MinHash LSH state so streaming chunks deduplicate globally across runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistentLshState {
    /// Exact 64-bit FNV-1a hashes of normalized shingle sequences seen in prior batches.
    pub seen_shingle_hashes: HashSet<u64>,
    /// Compact MinHash signatures of unique documents kept in prior batches.
    pub signatures: Vec<Vec<u64>>,
    /// Maximum number of full MinHash signatures retained in state to bound RAM/disk footprint.
    #[serde(default = "default_max_persistent_signatures")]
    pub max_signatures: usize,
    /// Transient in-memory LSH band index: (band_idx, band_hash) -> indices into `signatures`.
    #[serde(skip)]
    band_index: HashMap<(usize, u64), Vec<usize>>,
}

impl Default for PersistentLshState {
    fn default() -> Self {
        Self {
            seen_shingle_hashes: HashSet::new(),
            signatures: Vec::new(),
            max_signatures: default_max_persistent_signatures(),
            band_index: HashMap::new(),
        }
    }
}

impl PersistentLshState {
    pub fn new(max_signatures: usize) -> Self {
        Self {
            max_signatures,
            ..Default::default()
        }
    }

    /// Rebuilds the in-memory LSH band lookup table from stored signatures.
    pub fn rebuild_band_index(&mut self, num_bands: usize, rows_per_band: usize) {
        self.band_index.clear();
        let expected_len = num_bands * rows_per_band;
        for (sig_idx, sig) in self.signatures.iter().enumerate() {
            if sig.len() != expected_len {
                continue;
            }
            for band_idx in 0..num_bands {
                let start = band_idx * rows_per_band;
                let end = start + rows_per_band;
                let band_hash = fnv1a_64_u64s(&sig[start..end]);
                self.band_index
                    .entry((band_idx, band_hash))
                    .or_default()
                    .push(sig_idx);
            }
        }
    }

    /// Inserts a newly kept document's shingle sequence hash and MinHash signature into persistent state.
    pub fn record_document(
        &mut self,
        shingle_seq_hash: u64,
        signature: Vec<u64>,
        num_bands: usize,
        rows_per_band: usize,
    ) {
        self.seen_shingle_hashes.insert(shingle_seq_hash);
        if self.signatures.len() >= self.max_signatures {
            return;
        }
        let expected_len = num_bands * rows_per_band;
        if signature.len() != expected_len {
            return;
        }
        let sig_idx = self.signatures.len();
        for band_idx in 0..num_bands {
            let start = band_idx * rows_per_band;
            let end = start + rows_per_band;
            let band_hash = fnv1a_64_u64s(&signature[start..end]);
            self.band_index
                .entry((band_idx, band_hash))
                .or_default()
                .push(sig_idx);
        }
        self.signatures.push(signature);
    }

    /// Loads persistent LSH state from a JSON file (or returns an empty state if the file does not exist).
    pub fn load_or_default(path: &Path, num_bands: usize, rows_per_band: usize) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed reading LSH state file {}: {e}", path.display()))?;
        let mut state: Self = serde_json::from_slice(&bytes)
            .map_err(|e| format!("Failed parsing LSH state JSON {}: {e}", path.display()))?;
        state.rebuild_band_index(num_bands, rows_per_band);
        Ok(state)
    }

    /// Saves persistent LSH state atomically to a JSON file.
    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating parent dir {}: {e}", parent.display()))?;
        }
        let tmp_path = path.with_extension("json.tmp");
        let serialized = serde_json::to_vec(self)
            .map_err(|e| format!("Failed serializing LSH state: {e}"))?;
        std::fs::write(&tmp_path, serialized)
            .map_err(|e| format!("Failed writing temporary LSH state {}: {e}", tmp_path.display()))?;
        std::fs::rename(&tmp_path, path)
            .map_err(|e| format!("Failed committing LSH state {}: {e}", path.display()))?;
        Ok(())
    }
}

/// MinHash LSH Configuration parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinHashLshConfig {
    /// Number of universal hash permutations (typically 128).
    pub num_hashes: usize,
    /// Shingle word length k (default 5).
    pub shingle_size: usize,
    /// Number of LSH bands (b). Default: 16.
    pub num_bands: usize,
    /// Number of rows per band (r). Default: 8 (num_hashes = num_bands * rows_per_band = 128).
    pub rows_per_band: usize,
    /// Minimum Jaccard similarity threshold for pairwise deduplication confirmation. Default: 0.80.
    pub jaccard_threshold: f64,
    /// Maximum number of documents compared within a single LSH bucket to prevent O(N^2) blowups.
    #[serde(default = "default_max_bucket_size")]
    pub max_bucket_size: usize,
}

impl Default for MinHashLshConfig {
    fn default() -> Self {
        Self {
            num_hashes: 128,
            shingle_size: 5,
            num_bands: 16,
            rows_per_band: 8,
            jaccard_threshold: 0.80,
            max_bucket_size: default_max_bucket_size(),
        }
    }
}

/// Summary report of MinHash LSH deduplication run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeduplicationSummary {
    pub total_documents: usize,
    pub unique_documents_kept: usize,
    pub duplicate_documents_purged: usize,
    pub duplicate_clusters_count: usize,
    pub retention_ratio: f64,
}

/// High-performance MinHash LSH Deduplication Engine.
pub struct MinHashLshEngine {
    pub config: MinHashLshConfig,
    /// Coefficients (a_i, b_i) for universal hashing h_i(x) = (a_i * x + b_i).
    hash_coeffs: Vec<(u64, u64)>,
}

impl MinHashLshEngine {
    pub fn new(config: MinHashLshConfig) -> Self {
        assert_eq!(
            config.num_hashes,
            config.num_bands * config.rows_per_band,
            "num_hashes must equal num_bands * rows_per_band"
        );

        // Precompute deterministic pseudorandom universal hash coefficients
        let mut coeffs = Vec::with_capacity(config.num_hashes);
        let mut seed: u64 = 0x85ebca6b;
        for _ in 0..config.num_hashes {
            // Linear congruential generator for seeds
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let a = seed | 1; // ensure odd
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let b = seed;
            coeffs.push((a, b));
        }

        Self {
            config,
            hash_coeffs: coeffs,
        }
    }

    /// Generates word k-shingles from text and hashes them to 64-bit integers.
    pub fn extract_shingles(&self, text: &str) -> Vec<u64> {
        let words: Vec<&str> = text
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| c.is_ascii_punctuation()))
            .filter(|w| !w.is_empty())
            .collect();

        if words.is_empty() {
            return Vec::new();
        }

        let k = self.config.shingle_size;
        if words.len() < k {
            // For brief text, use single-word hashes or character shingles
            return words.iter().map(|w| fnv1a_64(w.to_lowercase().as_bytes())).collect();
        }

        let mut shingles = Vec::with_capacity(words.len() - k + 1);
        let mut buf = String::with_capacity(64);
        for i in 0..=(words.len() - k) {
            buf.clear();
            for j in 0..k {
                if j > 0 {
                    buf.push(' ');
                }
                buf.push_str(&words[i + j].to_lowercase());
            }
            shingles.push(fnv1a_64(buf.as_bytes()));
        }
        shingles
    }

    /// Computes m-dimensional MinHash signature vector, presence flag, and exact shingle-sequence hash.
    fn compute_signature_and_seq_hash(&self, text: &str) -> (Vec<u64>, bool, u64) {
        let shingles = self.extract_shingles(text);
        if shingles.is_empty() {
            return (vec![u64::MAX; self.config.num_hashes], false, 0);
        }

        let seq_hash = fnv1a_64_u64s(&shingles);
        let mut signature = vec![u64::MAX; self.config.num_hashes];
        for &s in &shingles {
            for (idx, &(a, b)) in self.hash_coeffs.iter().enumerate() {
                let h = a.wrapping_mul(s).wrapping_add(b);
                if h < signature[idx] {
                    signature[idx] = h;
                }
            }
        }
        (signature, true, seq_hash)
    }

    /// Computes m-dimensional MinHash signature vector for a document, along with a flag
    /// indicating whether the document produced at least one non-empty shingle.
    fn compute_signature_with_presence(&self, text: &str) -> (Vec<u64>, bool) {
        let (sig, has_shingles, _) = self.compute_signature_and_seq_hash(text);
        (sig, has_shingles)
    }

    /// Computes m-dimensional MinHash signature vector for a document.
    pub fn compute_signature(&self, text: &str) -> Vec<u64> {
        self.compute_signature_with_presence(text).0
    }

    /// Estimates exact Jaccard similarity between two MinHash signatures.
    pub fn signature_jaccard_similarity(sig1: &[u64], sig2: &[u64]) -> f64 {
        assert_eq!(sig1.len(), sig2.len());
        let matches = sig1.iter().zip(sig2.iter()).filter(|(&a, &b)| a == b).count();
        matches as f64 / sig1.len() as f64
    }

    /// Computes Jaccard similarity directly from pre-extracted shingle sets.
    fn shingle_set_jaccard(s1: &HashSet<u64>, s2: &HashSet<u64>) -> f64 {
        if s1.is_empty() && s2.is_empty() {
            return 1.0;
        }
        if s1.is_empty() || s2.is_empty() {
            return 0.0;
        }
        let (smaller, larger) = if s1.len() <= s2.len() { (s1, s2) } else { (s2, s1) };
        let intersection = smaller.iter().filter(|k| larger.contains(k)).count();
        let union = s1.len() + s2.len() - intersection;
        intersection as f64 / union as f64
    }

    /// Computes true Jaccard similarity between two texts using exact shingle set intersection.
    pub fn exact_jaccard_similarity(&self, text1: &str, text2: &str) -> f64 {
        let s1: HashSet<u64> = self.extract_shingles(text1).into_iter().collect();
        let s2: HashSet<u64> = self.extract_shingles(text2).into_iter().collect();
        Self::shingle_set_jaccard(&s1, &s2)
    }

    /// Parallel deduplication across a slice of document texts (stateless within-batch).
    /// Returns boolean mask: true = keep unique document, false = duplicate to purge.
    pub fn deduplicate_texts(&self, docs: &[&str]) -> (Vec<bool>, DeduplicationSummary) {
        self.deduplicate_texts_internal(docs, None)
    }

    /// Parallel deduplication across a slice of document texts with persistent cross-batch LSH state.
    /// Documents matching previously seen shingle hashes or LSH near-duplicates in `state` are purged,
    /// and newly kept documents are added into `state`.
    pub fn deduplicate_texts_with_state(
        &self,
        docs: &[&str],
        state: &mut PersistentLshState,
    ) -> (Vec<bool>, DeduplicationSummary) {
        self.deduplicate_texts_internal(docs, Some(state))
    }

    fn deduplicate_texts_internal(
        &self,
        docs: &[&str],
        mut persistent_state: Option<&mut PersistentLshState>,
    ) -> (Vec<bool>, DeduplicationSummary) {
        let n = docs.len();
        if n == 0 {
            return (
                Vec::new(),
                DeduplicationSummary {
                    total_documents: 0,
                    unique_documents_kept: 0,
                    duplicate_documents_purged: 0,
                    duplicate_clusters_count: 0,
                    retention_ratio: 1.0,
                },
            );
        }

        let b = self.config.num_bands;
        let r = self.config.rows_per_band;
        let bucket_cap = self.config.max_bucket_size.max(2);

        if let Some(ref mut st) = persistent_state {
            if st.band_index.is_empty() && !st.signatures.is_empty() {
                st.rebuild_band_index(b, r);
            }
        }

        // 1. Parallel signature & exact shingle-sequence hash generation
        let sig_results: Vec<(Vec<u64>, bool, u64)> = docs
            .par_iter()
            .map(|text| self.compute_signature_and_seq_hash(text))
            .collect();

        // 1b. Cross-batch check against persistent LSH state (if provided)
        let mut cross_batch_purged = vec![false; n];
        let mut cross_batch_dup_count = 0usize;
        if let Some(ref st) = persistent_state {
            for (doc_id, (sig, has_shingles, seq_hash)) in sig_results.iter().enumerate() {
                if !*has_shingles {
                    continue;
                }
                if st.seen_shingle_hashes.contains(seq_hash) {
                    cross_batch_purged[doc_id] = true;
                    cross_batch_dup_count += 1;
                    continue;
                }
                let mut matched_prior = false;
                let mut checked_priors: HashSet<usize> = HashSet::new();
                for band_idx in 0..b {
                    let start = band_idx * r;
                    let end = start + r;
                    let band_hash = fnv1a_64_u64s(&sig[start..end]);
                    if let Some(prior_bucket) = st.band_index.get(&(band_idx, band_hash)) {
                        for &prior_idx in prior_bucket.iter().rev().take(bucket_cap) {
                            if !checked_priors.insert(prior_idx) {
                                continue;
                            }
                            let sig_sim =
                                Self::signature_jaccard_similarity(sig, &st.signatures[prior_idx]);
                            if sig_sim >= self.config.jaccard_threshold {
                                matched_prior = true;
                                break;
                            }
                        }
                    }
                    if matched_prior {
                        break;
                    }
                }
                if matched_prior {
                    cross_batch_purged[doc_id] = true;
                    cross_batch_dup_count += 1;
                }
            }
        }

        // 2. Within-Batch LSH Band Bucketing (skip empty/shingle-less or cross-batch-purged documents)
        let mut buckets: HashMap<(usize, u64), Vec<usize>> = HashMap::new();
        for (doc_id, (sig, has_shingles, _)) in sig_results.iter().enumerate() {
            if !*has_shingles || cross_batch_purged[doc_id] {
                continue;
            }
            for band_idx in 0..b {
                let start = band_idx * r;
                let end = start + r;
                let band_slice = &sig[start..end];
                let band_hash = fnv1a_64_u64s(band_slice);
                buckets.entry((band_idx, band_hash)).or_default().push(doc_id);
            }
        }

        // 3. Candidate Pair Verification & DSU Clustering (bounded per bucket + lazy shingle cache)
        let mut dsu = DisjointSet::new(n);
        let mut verified_pairs: HashSet<(usize, usize)> = HashSet::new();
        let mut shingle_cache: HashMap<usize, HashSet<u64>> = HashMap::new();

        for bucket in buckets.values() {
            if bucket.len() < 2 {
                continue;
            }
            let effective_len = bucket.len().min(bucket_cap);
            for i in 0..effective_len {
                for j in (i + 1)..effective_len {
                    let u = bucket[i];
                    let v = bucket[j];

                    if dsu.find(u) == dsu.find(v) {
                        continue;
                    }

                    let pair_key = (u.min(v), u.max(v));
                    if !verified_pairs.insert(pair_key) {
                        continue;
                    }

                    let sig_sim =
                        Self::signature_jaccard_similarity(&sig_results[u].0, &sig_results[v].0);
                    if sig_sim >= (self.config.jaccard_threshold - 0.08) {
                        shingle_cache
                            .entry(u)
                            .or_insert_with(|| self.extract_shingles(docs[u]).into_iter().collect());
                        shingle_cache
                            .entry(v)
                            .or_insert_with(|| self.extract_shingles(docs[v]).into_iter().collect());
                        let exact_sim =
                            Self::shingle_set_jaccard(&shingle_cache[&u], &shingle_cache[&v]);
                        if exact_sim >= self.config.jaccard_threshold {
                            dsu.union(u, v);
                        }
                    }
                }
            }
        }

        // 4. Resolve clusters: Keep the longest document in each cluster
        let mut clusters: HashMap<usize, Vec<usize>> = HashMap::new();
        for doc_id in 0..n {
            if cross_batch_purged[doc_id] {
                continue;
            }
            let root = dsu.find(doc_id);
            clusters.entry(root).or_default().push(doc_id);
        }

        let mut keep_mask = vec![false; n];
        let mut duplicate_clusters = cross_batch_dup_count;
        let mut kept_count = 0usize;

        for members in clusters.values() {
            if members.len() > 1 {
                duplicate_clusters += 1;
                if let Some(&best_doc_id) = members.iter().max_by_key(|&&id| docs[id].len()) {
                    keep_mask[best_doc_id] = true;
                    kept_count += 1;
                }
            } else if let Some(&single_id) = members.first() {
                keep_mask[single_id] = true;
                kept_count += 1;
            }
        }

        // 5. Record all newly kept unique documents into persistent LSH state
        if let Some(st) = persistent_state {
            for (doc_id, &kept) in keep_mask.iter().enumerate() {
                let (ref sig, has_shingles, seq_hash) = sig_results[doc_id];
                if kept && has_shingles {
                    st.record_document(seq_hash, sig.clone(), b, r);
                }
            }
        }

        let purged_count = n - kept_count;
        let retention = kept_count as f64 / n as f64;

        (
            keep_mask,
            DeduplicationSummary {
                total_documents: n,
                unique_documents_kept: kept_count,
                duplicate_documents_purged: purged_count,
                duplicate_clusters_count: duplicate_clusters,
                retention_ratio: retention,
            },
        )
    }
}

/// Safe, endian-independent FNV-1a 64-bit hash over a slice of u64 values (zero unsafe code).
fn fnv1a_64_u64s(u64s: &[u64]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &val in u64s {
        for b in val.to_le_bytes() {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_minhash_identical_documents_yield_similarity_one() {
        let engine = MinHashLshEngine::new(MinHashLshConfig::default());
        let text1 = "The solar system consists of the Sun and the astronomical objects bound in orbit around it.";
        let text2 = "The solar system consists of the Sun and the astronomical objects bound in orbit around it.";
        let sig1 = engine.compute_signature(text1);
        let sig2 = engine.compute_signature(text2);
        let sim = MinHashLshEngine::signature_jaccard_similarity(&sig1, &sig2);
        assert!((sim - 1.0).abs() < 1e-6);
        assert_eq!(engine.exact_jaccard_similarity(text1, text2), 1.0);
    }

    #[test]
    fn test_minhash_near_duplicates_clustered_and_purged() {
        let engine = MinHashLshEngine::new(MinHashLshConfig::default());
        let doc1 = "Quantum mechanics is a fundamental theory in physics that describes the physical properties of nature at atomic and subatomic scales.";
        let doc2 = "Quantum mechanics is a fundamental theory in physics that describes the physical properties of nature at atomic and subatomic scales! Published on June 2024."; // Near duplicate with small suffix
        let doc3 = "The French Revolution was a period of political and societal change in France that began with the Estates General of 1789."; // Completely distinct

        let docs = vec![doc1, doc2, doc3];
        let (mask, summary) = engine.deduplicate_texts(&docs);

        assert_eq!(summary.total_documents, 3);
        assert_eq!(summary.unique_documents_kept, 2);
        assert_eq!(summary.duplicate_documents_purged, 1);
        assert_eq!(summary.duplicate_clusters_count, 1);

        // doc3 must be kept
        assert!(mask[2]);
        // Out of doc1 and doc2, the longer one (doc2) should be kept
        assert!(mask[1]);
        assert!(!mask[0]);
    }

    #[test]
    fn test_empty_documents_do_not_collide_in_lsh_buckets() {
        let engine = MinHashLshEngine::new(MinHashLshConfig::default());
        let docs = vec!["", "   ", "!!!", "A real document with meaningful words for testing."];
        let (mask, summary) = engine.deduplicate_texts(&docs);
        assert_eq!(summary.duplicate_clusters_count, 0);
        assert_eq!(summary.unique_documents_kept, 4);
        assert!(mask.iter().all(|&k| k));
    }

    #[test]
    fn test_cross_batch_persistent_lsh_deduplication() {
        let engine = MinHashLshEngine::new(MinHashLshConfig::default());
        let mut state = PersistentLshState::default();

        let batch1 = vec![
            "Photosynthesis is the biological process used by plants and algae to convert light energy into chemical energy.",
            "General relativity is the geometric theory of gravitation published by Albert Einstein in 1915.",
        ];
        let (mask1, summary1) = engine.deduplicate_texts_with_state(&batch1, &mut state);
        assert_eq!(summary1.unique_documents_kept, 2);
        assert!(mask1[0] && mask1[1]);

        // Batch 2 contains an exact duplicate of batch1[0], a near-duplicate of batch1[1], and one new document.
        let batch2 = vec![
            "Photosynthesis is the biological process used by plants and algae to convert light energy into chemical energy.",
            "General relativity is the geometric theory of gravitation published by Albert Einstein in 1915.",
            "Ribosomes synthesize polypeptide chains from messenger RNA templates inside living cells.",
        ];
        let (mask2, summary2) = engine.deduplicate_texts_with_state(&batch2, &mut state);
        assert_eq!(summary2.total_documents, 3);
        assert_eq!(summary2.unique_documents_kept, 1);
        assert_eq!(summary2.duplicate_documents_purged, 2);
        assert!(!mask2[0]);
        assert!(!mask2[1]);
        assert!(mask2[2]);
    }
}
