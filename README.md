# Redrob AI Hackathon — Hybrid Candidate Ranking System

## Approach

This system ranks 100,000 candidates for a Senior AI Engineer role at Redrob AI (Pune/Noida) using a hybrid multi-signal architecture. The pipeline begins with sentence-transformer embeddings (`all-MiniLM-L6-v2`) combined with BM25 for hybrid retrieval, producing semantic + lexical similarity scores for each candidate against the job description. These scores feed into a 92-feature extraction stage spanning trap detection (honeypot, keyword-stuffer), title/role matching, AI/ML domain depth, company quality, career trajectory, behavioral availability, and interaction signals. An XGBoost learning-to-rank model trained on synthetic tier labels generates raw scores, followed by post-processing that applies smooth sigmoid penalties for inactivity, long notice periods, and irrelevant roles while preserving hard binary cuts only for extreme cases (honeypots, deliberate keyword stuffing, fictional companies).

The system beats simple keyword matching by understanding career trajectory (did titles improve over time?), company quality (product vs services, startup vs big-tech), behavioral signals (recruiter response rate, profile completeness, github activity), and AI domain depth (LLM experience months, embedding/vector DB experience, search-ranking expertise). The 92 features were selected iteratively after error analysis showed that single-feature dominance (e.g., 67.5% weight on required_skill_coverage) led to poor label separation — the expanded feature set distributes importance across honeypot detection (29%), services-only flags (20%), company quality (7%), and experience range (4%).

Trap handling uses two dedicated detectors: honeypot detection identifies test entries by looking for impossible timelines (expert-level proficiency with zero months duration, multiple "skill expert" claims without career corroboration) and unrealistic skill combinations; keyword-stuffer detection flags candidates who claim many AI/ML skills in their skills section but whose career history descriptions contain no corresponding AI/ML keywords. Both detectors produce continuous suspicion scores (0-1) that feed into the feature matrix rather than binary exclude/include decisions.

## Repository Structure

```
redrob-ranker/
├── data/
│   └── candidates.jsonl           # 100K candidate profiles
├── embeddings/
│   ├── candidate_embeddings.npy    # 100Kx384 sentence-transformer embeddings
│   ├── candidate_ids.json          # ID mapping for embedding index
│   ├── jd_embedding.npy           # JD embedding vector
│   ├── jd_skills_embedding.npy    # JD skills-section embedding
│   ├── jd_exp_embedding.npy       # JD experience-section embedding
│   ├── skill_embeddings.npy       # Candidate skill-only embeddings
│   ├── bm25_index.pkl             # BM25 index for lexical retrieval
│   ├── bm25_tokenized.pkl         # Tokenized BM25 corpus
│   └── precomputed_scores.npz     # Cosine sims, BM25, section similarities
├── models/
│   ├── ltr_xgb.json               # Trained XGBoost model (92 features)
│   ├── feature_matrix.npy         # 100Kx92 feature matrix
│   ├── feature_matrix_ids.json    # ID mapping for feature matrix
│   ├── training_metadata.json     # Feature importances, validation metrics
│   └── reasoning_cache.json       # Pre-generated reasoning strings
├── scripts/
│   ├── rank.py                    # Main ranking script (the reproducible step)
│   ├── preprocess.py              # 92-feature extraction pipeline
│   ├── embed_candidates.py        # Sentence-transformer + BM25 precomputation
│   ├── train_ltr.py               # XGBoost training with oracle scores
│   ├── jd_features.py             # JD profile config and feature name registry
│   ├── trap_detection.py          # Honeypot and keyword-stuffer detectors
│   ├── finalize_submission.py     # Reasoning generation + validation
│   ├── validate_submission.py     # Format validation checker
│   ├── error_analysis.py          # Top-100 quality scan
│   └── app.py                     # Streamlit demo app
├── requirements.txt               # Python dependencies
├── submission_final.csv           # Final submission (100 rows)
├── submission_metadata.yaml        # Hackathon metadata
├── run_pipeline.py                # Cross-platform pipeline runner
└── README.md                      # This file
```

## Setup

```bash
pip install -r requirements.txt
```

Python 3.11 recommended. CPU only, no GPU required. ~16 GB RAM recommended.

The dataset (`data/candidates.jsonl`) is required. It is not included in this repository but should be placed in the `data/` directory.

## Pre-computation (Run Once, NOT Part of the 5-Minute Ranking Window)

These steps generate embeddings, feature matrices, and the XGBoost model. They take ~45 minutes total and must be run before the ranking step. Pre-computed artifacts are already committed to this repository — you do NOT need to run these steps to reproduce the submission.

```bash
# Step 1: Generate candidate embeddings and BM25 index
python scripts/embed_candidates.py \
  --candidates data/candidates.jsonl \
  --output-dir embeddings

# Step 2: Extract 92 features for all candidates
python scripts/preprocess.py \
  --candidates data/candidates.jsonl \
  --output models/feature_matrix.npy

# Step 3: Train XGBoost LTR model
python scripts/train_ltr.py \
  --feature-matrix models/feature_matrix.npy \
  --candidates data/candidates.jsonl \
  --output models/ltr_xgb.json
```

## Ranking Step (Completes in <5 Minutes on CPU, No GPU, No Network)

This is the reproducible submission step. It loads pre-computed embeddings, extracts features on-the-fly for the 100K candidates, applies the XGBoost model, applies post-processing rules, and outputs the ranked CSV.

```bash
python scripts/rank.py \
  --candidates data/candidates.jsonl \
  --precomputed-dir embeddings \
  --model models/ltr_xgb.json \
  --out submission.csv

# Then generate reasoning strings and produce final output:
python scripts/finalize_submission.py \
  --ranked submission.csv \
  --candidates data/candidates.jsonl \
  --output submission_final.csv
```

Runtime: ~1-2 minutes on a modern CPU with 16 GB RAM. No GPU required. No network calls during ranking.

Validate the output:

```bash
python scripts/validate_submission.py submission_final.csv
```

## Compute Environment

- Python 3.11
- CPU only (no GPU)
- No network calls during ranking
- ~16 GB RAM recommended
- Ranking step: ~1-2 minutes
- Pre-computation: ~45 minutes (run once)

## Key Design Decisions

- **Hybrid (semantic + BM25) over pure semantic**: Semantic embeddings capture meaning but miss exact keyword matches (e.g., "FAISS" vs "vector database"). BM25 catches exact term overlap. The hybrid score (0.5 * cosine + 0.5 * BM25 normalized) outperformed either alone in early testing. This is critical for a JD that uses both specific tool names (FAISS, Qdrant) and conceptual descriptions (semantic search, information retrieval).

- **XGBoost over a neural ranker**: The competition requires CPU-only ranking under 5 minutes. XGBoost trains on 100Kx92 features in under 60 seconds and predicts in under 10 seconds. A transformer-based cross-encoder would take 30+ minutes for 100K candidates on CPU. XGBoost also provides feature importances for debugging — we could identify that honeypot_suspicion_score carried 29% weight and services_only carried 20%, which matched our domain understanding.

- **92 features, each mapping to a specific JD signal**: Rather than dumping raw profile fields into the model, each feature answers a specific question: "Does this candidate have search-ranking experience?" (search_ranking_experience_months), "What fraction of their career was at product companies?" (product_company_ratio), "How recently were they active?" (last_active_days_ago). This makes the model decisions interpretable and allows targeted debugging (e.g., we noticed score cliffs from hard binary penalties and replaced them with sigmoid functions).

- **Trap detection as continuous signals, not binary filters**: Honeypots and keyword-stuffers get suspicion scores (0-1) rather than being excluded. This lets the model learn that mild anomalies (0.3 suspicion) should have a small penalty while severe cases (0.7+) should be heavily downweighted. The training labels already encode these penalties, so the model learns to discount suspicious profiles naturally.

- **Behavioral signals as multipliers, not primary signals**: Availability signals (last_active, open_to_work, notice_period, recruiter_response_rate) are aggregated into composite features (availability_composite, time_to_hire_estimate) that modulate the primary skill-match signal. A candidate with perfect skills but 18-month inactivity gets a sigmoid penalty; a candidate with good skills and immediate availability gets a small boost.

- **The "founding team" signal**: The JD explicitly asks for "Founding Team" members. We engineered a founding_role_flag that detects titles containing "founder", "co-founder", "founding engineer", or "founding member" in the career history. While only 0/100K candidates in this dataset had such roles, the feature architecture is in place and would provide a 1.5x boost in the synthetic label generator for any future dataset containing startup founding experience.

## Design Decisions and Tradeoffs

- **Oracle regression over pairwise LTR**: The original approach used synthetic tier labels from a weighted feature sum — creating a circular training loop where XGBoost simply memorized the label formula. We replaced it with a deterministic `oracle_score()` that reads raw candidate fields (title, career history descriptions, company names, experience years, location, availability signals) and computes a continuous 0–100 ground-truth score. XGBoost is then trained to predict this oracle score from the 92-feature matrix. This breaks the circular dependency: the model must actually learn which feature patterns correspond to good candidates, rather than re-weighting the same features that generated the label. Tradeoff: the oracle is still a heuristic (not ground-truth hiring decisions) and may miss subtle signals a human recruiter would catch. However, it generalizes beyond any single weighted formula because XGBoost can discover non-linear interactions the oracle creator never encoded.

- **92 hand-engineered features vs. end-to-end deep learning**: Using 92 features makes every model decision interpretable — we can see that `honeypot_suspicion_score` carries 29% weight and `services_only` carries 20%. Error analysis is straightforward (dig into a low-ranked candidate's features to understand why). Tradeoff: we may miss subtle interaction patterns that a transformer cross-encoder could capture. Given the 5-minute CPU constraint, this was the correct choice, but a distilled cross-encoder would likely improve NDCG if compute allowed.

- **Sigmoid penalties over hard binary cuts**: Early versions used `if inactive > 1 year: score *= 0.1`, which created score cliffs — candidates just below the threshold scored dramatically higher than those just above. The smooth sigmoid approach (`sigmoid_penalty(value, threshold, steepness)`) produces continuous penalties: a candidate inactive for 364 days gets a mild penalty, one inactive for 366 days gets a slightly larger penalty. Tradeoff: harder to reason about exact cutoffs, but produces more stable rankings and avoids adversarial threshold gaming.

- **CPU-only XGBoost vs. cross-encoder re-ranking**: A two-stage approach (XGBoost top-500 → cross-encoder re-rank to top-100) would likely improve ranking quality for the critical head of the list. We chose not to pursue this because: (a) the competition requires <5 minutes wall-clock on CPU, (b) a MiniLM cross-encoder would take ~30s for 500 pairs, leaving headroom, but (c) we could not validate the cross-encoder would actually improve over XGBoost alone given the synthetic oracle labels. Worth exploring if compute budget allows.

- **Single-model vs. ensemble**: A single XGBoost model is fast, simple to reproduce, and avoids the memory overhead of multiple models. Tradeoff: an ensemble (e.g., XGBoost + LightGBM + CatBoost with different feature subsets) would likely be more robust and achieve higher NDCG at the cost of reproducibility complexity and 3x inference time.

- **No company-name disambiguation**: Companies like "Amazon" could be Amazon Web Services (cloud, product) or Amazon Fulfillment (warehouse, not product-relevant). We treat any mention of "Amazon" as a product-company signal. A proper entity-resolution step would improve company-quality features but was deemed too complex for the competition timeline.

## Known Limitations

1. **Oracle scores are heuristic, not real labels**: The `compute_oracle_score()` function was designed by reading the JD and making reasonable assumptions about what matters. It may miss important signals or over-weight certain factors. A real hiring dataset with actual interview outcomes would produce a more accurate model.

2. **Six features recently fixed from zero importance**: `career_progression_score`, `cv_speech_robotics_flag`, `big_tech_experience`, `career_gap_months`, `last_promotion_years_ago`, and `founding_role_flag` were all hardcoded to constant values in earlier versions, giving them 0.0 XGBoost importance. While we've now implemented proper computation for all six, they may still show low importance after retraining if the dataset lacks variance on these dimensions.

3. **Honeypot detection is pattern-based, not adaptive**: `detect_honeypot()` and `detect_keyword_stuffer()` use hand-crafted rules (impossible timelines, skill-claim-vs-description gaps). A well-crafted adversarial test entry that avoids these patterns could evade detection. An anomaly-detection model would be more robust.

4. **No cross-encoder re-ranking capacity**: The final ranking is single-stage XGBoost. A cross-encoder re-ranker would better capture nuanced query-document relevance for the critical top-100 but was ruled out by the CPU/time constraint.

5. **Career-history parsing is fragile**: The oracle score and many features depend on structured `career_history` fields. Candidates with missing, truncated, or poorly formatted career entries get lower oracle scores and may be under-ranked regardless of actual quality. Two candidates with identical backgrounds but different data quality could receive very different scores.

6. **Reasoning strings use candidate-specific data but may repeat phrases**: While we generate reasoning from actual career data (titles, companies, skills, description snippets), the structure follows templates that could produce similar-sounding sentences for similar candidates. The `validate_reasoning_batch()` function catches exact duplicates and >8-consecutive-word overlaps but cannot guarantee every reasoning string is stylistically unique.

7. **Single-model, no calibration set**: The XGBoost model was trained and evaluated on the full dataset without a held-out calibration set. Scores are relative (ranking), not absolute probabilities. The `calibrate_scores()` step applies a heuristic boost, not a proper Platt scaling or isotonic regression.

8. **Submission format is fragile**: The competition requires exactly 100 rows with ranks 1-100, scores non-increasing, all `candidate_id`s from the dataset, and honeypot rate ≤10%. Any off-by-one bug, candidate_id typo, or score-ordering issue would cause rejection. The `validate_submission.py` script catches these issues.

## Evaluation

The top-100 submission passed all format validation checks (100 rows, ranks 1-100 each once, scores non-increasing) and the following quality checks:

- **0 honeypots** in top 100 (0% — well under the 10% limit)
- **0 irrelevant titles** (no Operations Manager, Graphic Designer, Sales Executive, etc.)
- **0 candidates outside India** (all 100 are India-based)
- **0 fictional companies** (no Pied Piper, Dunder Mifflin, etc.)
- **5 services-background candidates** (all in bottom ranks)
- **Reasoning-score alignment**: All verdicts match score bands (no "Excellent fit" for score < 0.40)
- **Score floor**: 0.020 (prevents exact-zero scores for rank 100)
