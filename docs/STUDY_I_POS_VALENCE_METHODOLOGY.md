# Study I — POS tagging and emotional valence

**Milestone:** 3 December 2026 · Task 3 — Linguistic Properties & Resources  
**Status:** methodological proposal and repository audit; no annotation model has been executed or validated.  
**Scope:** Study I of de Varda et al.; POS and valence only.

## 1. Motivation and available data

The project aims to reproduce WITHIN and ACROSS encoding and investigate whether linguistic properties are associated with cross-lingual transfer. POS distribution describes grammatical composition; lexical and contextual valence describe distinct aspects of affective content. Neither property is provided as a label in the Study I transcription tables. Automatically derived values will be treated as estimates, not ground truth or measures of the listeners' emotions.

The supplied `project.zip` is consistent with the authors' [public repository](https://github.com/Andrea-de-Varda/multilingual-models-brain). Its apparent project-specific additions are `notebooks/study_i_global_eda.ipynb` and two PNG figures in `notebooks/figures/`. A full commit-level diff was not performed. The repository README corresponds to the expanded 2026 paper, [A shared meaning component across languages in the human brain](https://doi.org/10.1038/s41593-026-02523-6); the provided PDF is the November 2025 preprint, DOI [10.1101/2025.02.01.636044](https://doi.org/10.1101/2025.02.01.636044). The Study I scope is retained; later-study assets are used only as methodological resources.

Relevant inspected files:

- `transcribed/<lang>.csv`: `text,start,end`, no POS or valence fields. English is an extra transcription, not one of the 12 experimental languages.
- `notebooks/study_i_global_eda.ipynb`: descriptive EDA, with source-row IDs and Unicode normalization; it reports 8,431 source rows and 8,310 normalized lexical tokens over full transcripts. Preserve a separate contextual input with case, punctuation, numbers and diacritics; EDA normalization is not suitable for parsing.
- `fit_encoding.py:62–82`, `demo/demo_utils.py:37–46,139–151`: restrict word offsets to 260 s; aggregate words into 130 two-second TRs by end timestamp. The processed `data/dict_fROI` is already aligned with a six-second hemodynamic lag. Do not shift it again.
- `additional_analyses/control/perturbation/perturbation_materials.py` and the Pereira counterpart: English NLTK POS tagging, not multilingual Study I labels.
- `additional_analyses/residualize_info/features/features_semantics.csv`: 1,000 English Tuckute2024 baseline sentences, all with `rating_valence_mean` (observed range 1–6.5), plus arousal and other behavioral ratings. `prepare_features.py:25–71` documents their provenance. These are external reference labels, not Study I annotations. Tuckute's actual prompt measures positive affect on a 1–7 scale (absence of positivity to strong positivity), not a strictly bipolar negative-to-positive scale. Use it as a positivity benchmark, not an interchangeable VAD gold standard.

### 1.1 Audit of available transcription rows

The following counts were computed directly from the CSVs in the archive; these are source rows, not necessarily linguistic words. The cutoff is the original code's `end <= 260`.

| Language | Code | Full rows | Scanned-window rows | Excluded rows | Last end (s) |
|---|---|---:|---:|---:|---:|
| Afrikaans | af | 765 | 674 | 91 | 296.10 |
| Dutch | nl | 822 | 642 | 180 | 335.76 |
| Farsi | fa | 740 | 723 | 17 | 265.92 |
| French | fr | 760 | 760 | 0 | 259.46 |
| Lithuanian | lt | 601 | 530 | 71 | 289.26 |
| Marathi | mr | 634 | 442 | 192 | 362.60 |
| Norwegian | no | 723 | 579 | 144 | 322.58 |
| Romanian | ro | 764 | 666 | 98 | 299.60 |
| Spanish | es | 738 | 576 | 162 | 339.32 |
| Tamil | ta | 514 | 319 | 195 | 395.48 |
| Turkish | tr | 531 | 456 | 75 | 299.00 |
| Vietnamese | vi | 839 | 740 | 99 | 291.96 |
| **Total** | | **8,431** | **7,107** | **1,324** | |

Use the full transcription only for separately labeled descriptive analyses. For primary brain-aligned annotations, truncate before contextual inference; do not allow words after the cutoff to influence labels. The EDA should also report a scanned-window version of its descriptive metrics. Verify timestamp origins against the original audio if anomalies emerge; audio is not bundled and can be retrieved through the upstream release. No claim is made here about why individual recordings extend beyond 260 s.

## 2. Part-of-speech (POS)

### 2.1 Definition and measurement

POS describes the grammatical role of a linguistic word in context, e.g. noun, verb, adjective or determiner. Use the 17 [Universal Dependencies UPOS](https://universaldependencies.org/u/pos/) classes rather than incompatible language-specific tagsets. Retain all UPOS labels, with PUNCT and SYM reported separately and excluded from the primary lexical distribution; NUM remains eligible. X/unresolved are reported separately, not silently converted to NOUN. For each category k, report count and proportion n_k / N_eligible, plus annotation coverage and the denominator. A secondary content-word share can combine NOUN, PROPN, VERB, ADJ and ADV; explicitly define the grouping and exclude AUX from VERB in the primary representation.

### 2.2 Candidate methods and experiment order

| ID | Approach | Purpose | Expected risk |
|---|---|---|---|
| POS-0 | Most frequent UPOS from external labeled UD training data | Minimal baseline | Ignores context |
| POS-1 | Stanza native-language tokenization, MWT, POS and lemma | Primary method; common annotation convention | Literary/ASR domain shift, segmentation errors |
| POS-2 | Stanza with pretokenized input and independently established sentence boundaries | Compare against original timestamp units | Incorrectly constrains clitics, punctuation and Vietnamese word boundaries |
| POS-3 | UDPipe with pinned UD models | Alternative parser; agreement and error analysis | Shared treebanks imply correlated errors |
| POS-4 | Instruction-tuned multilingual LLM with indexed tokens and structured UPOS output | Optional fallback, selected failure cases | Hallucinated/dropped tokens, inconsistent outputs, weak low-resource languages |

POS-2 is an intentionally constrained comparison, not a recommended replacement for true linguistic segmentation. Do not translate sentences and project English tags onto source words: POS is language-specific and translation can change grammatical categories.

### 2.3 Coverage and alignment

Stanza has UD models for all 12 languages; UDPipe 2 also lists coverage for all 12. Norwegian `no` in the archive must be mapped to the matching written variety (`nb` for Bokmål, subject to verification; `nn` if Nynorsk). Model support is not demonstrated accuracy in this corpus. Stanza's published v1.5.1 UD 2.12 end-to-end UPOS scores include Afrikaans AfriBooms 98.60, Marathi UFAL 85.78, Tamil TTB 78.51 and Vietnamese VTB 81.48; these are external benchmarks, not expected Study I results. See [performance table](https://stanfordnlp.github.io/stanza/performance.html).

Construct a text from ordered source rows, preserving punctuation and case. Record character ranges for every row in the reconstructed text (if changing whitespace or Unicode, maintain an explicit reversible mapping). Run the tagger on coherent sentences or blocks, then link parser tokens to overlapping source-character spans. UD multiword expansions inherit the parent token span; retain separate linguistic-word IDs and a many-to-many link table. Do not align by array index. Examples needing inspection: Romanian clitics such as `Tăiați-i!` (present in the full transcript, outside the cutoff), French contractions, Persian spacing, and Vietnamese syllables separated by whitespace. For merged words, take the earliest linked onset and latest linked offset as an approximate interval; for split source rows, reuse the parent timestamp and mark timing as approximate. Do not fabricate subword times. Keep all ambiguous/unmapped cases in the audit.

### 2.4 Validation and decision rule

Use a deterministic seed and contiguous sentence samples, initially Romanian, Spanish and French plus a segmentation stress language (Vietnamese or Tamil), then all 12. French belongs to a different passage group from Romanian/Spanish in the paper. For each language, aim for 100–150 eligible manually labeled words, ideally by two fluent readers following UD guidelines; retain independent labels, resolve disagreements, report agreement and uncertainty. Sample random sentences and a separate challenge set (clitics, ambiguity, transcription errors); avoid treating the challenge set as representative. Compare segmentation and UPOS against adjudicated annotations with span-aware tokenization F1, UPOS accuracy on aligned units, end-to-end UPOS F1, macro F1 and confusion matrices. Report mapping coverage, unmatched units and split/merge rates separately. Tool agreement alone is not validation.

Proposed pilot gate (to be agreed before running): at least 95% source-row mapping coverage, end-to-end UPOS F1 >= 0.85 and macro F1 >= 0.75 on audited data, with no severe systematic category bias. Report confidence intervals; treat near-threshold or underpowered results as provisional. If fluent reviewers are unavailable, mark the language unvalidated even when external UD benchmarks look good. Failed alignment, insufficient accuracy, or absent reference labels are separate outcomes. No selective removal based on brain encoding scores.

## 3. Emotional valence

### 3.1 Definition and measurement levels

Valence is the pleasant/unpleasant dimension of affect. It is not arousal (intensity), a discrete emotion class, or the actual experience of the fMRI participant. Operationalize two separate features:

1. **Lexical valence:** typical affective association of a word in isolation, estimated from ratings or a lexicon. Use a fixed common scale, e.g. [-1,1], with a documented transformation from the source scale (NRC v1 [0,1] -> 2v-1). A missing lookup is NA, not zero. Preserve original values and version. Report token and unique-type coverage, both over eligible words and over content words separately.
2. **Contextual affect:** expressed narrative/sentence polarity or positivity in context. Keep classifier polarity, LLM rating, and Tuckute-style positive-affect rating separate until construct equivalence is demonstrated. For a three-way classifier, use P(positive)-P(negative) as a signed sentiment proxy, not a calibrated human valence score. Preserve the full probabilities. A neutral label is different from uncertainty, mixed affect, or no available estimate.

Example (constructed, not a measured dataset result): “She was not happy.” A word lookup may assign a positive value to “happy”; a context-sensitive approach should account for negation. Narrative threats, quoted speech, irony and character-vs-narrator perspective provide similar tests.

### 3.2 Candidate methods

| ID | Approach | What it tests | Main limitation |
|---|---|---|---|
| VAL-0 | Constant neutral/mean score, depending on target | Minimal baseline | No discrimination; correlation undefined for a constant |
| VAL-1 | NRC VAD v1 translated lexicon, exact normalized surface lookup | Coverage without lemmatizer | Inflected forms and lexical gaps |
| VAL-2 | NRC VAD v1 with surface then lemma fallback; log collisions | Coverage gain vs. errors introduced by lemma | POS/lemma errors, translation ambiguity |
| VAL-3 | Native human-rated lexical norms where available | Independent lexical cross-check | Different vocabularies, scales, cultures |
| VAL-4 | Cardiff XLM-T sentence sentiment (`cardiffnlp/twitter-xlm-roberta-base-sentiment`) | Direct contextual polarity | Twitter domain; only fr/es directly fine-tuned among Study I languages |
| VAL-5 | Translate complete source sentences with NLLB-200, then English contextual classifier | Common scoring language | Translation changes nuance and emotional meaning |
| VAL-6 | Multilingual instruction model with fixed rating rubric, JSON, abstention and repeatability checks | Contextual rating, including Tuckute-style positivity | Calibration, cultural/domain variation, model sensitivity |
| VAL-7 | Optional frozen multilingual sentence embeddings + Ridge trained on 1,000 Tuckute English ratings | Supervised prediction of positive-affect rating; transfer feasibility | English-only labels, target is positivity, out-of-domain transfer |

NRC v1 provides human English ratings and 2022 machine-translated word lists for all 12 Study I languages. These are transferred English norms, not native-speaker gold labels. Version 2 has a larger English inventory; do not assume the same multilingual expansion. Normalize NFC and case for lookup but preserve diacritics and script. Keep exact/lemma lookup flags and all collisions; for conflicting translated entries predefine aggregation (e.g. mean with dispersion) and abstain on severe conflict. Assess lookup coverage per language, including missing rare/inflected terms. Native lexical resources confirmed as candidates include FAN (French, 1,031 words), Stadthagen-Gonzalez et al. (Spanish, 14,031 words), and Moors et al. (Dutch, 4,300 words). Other native resources require further inventory and license checks; no claim that none exist.

For VAL-5 preserve original sentence IDs and intervals. Translate sentences, not individual words, and never attach translated token timestamps to the source. Evaluate translation adequacy and valence preservation with bilingual readers; a failed translation yields an unavailable score. NLLB-200 is a research translation model, not an emotion model. Use the same English scoring method for translated inputs, and compare with direct multilingual predictions. For VAL-6 lock the model ID/revision, prompt, context length, temperature/seed where supported, output schema and rubric before validation; log invalid outputs and disagreements between repeats. Do not use an LLM's claimed confidence as evidence of calibration.

### 3.3 Language coverage (resource availability, not corpus performance)

| Language | Stanza | UDPipe 2 | NRC VAD v1 translated | Native norm candidate verified | Cardiff direct fine-tuning | NLLB-200 candidate code |
|---|---|---|---|---|---|---|
| Afrikaans | af | yes | yes | not inventoried | no | afr_Latn |
| Dutch | nl | yes | yes | Moors | no | nld_Latn |
| Farsi | fa | yes | yes | not inventoried | no | pes_Arab |
| French | fr | yes | yes | FAN | yes | fra_Latn |
| Lithuanian | lt | yes | yes | not inventoried | no | lit_Latn |
| Marathi | mr | yes | yes | not inventoried | no | mar_Deva |
| Norwegian | nb/nn | yes | yes | not inventoried | no | nob_Latn / nno_Latn |
| Romanian | ro | yes | yes | not inventoried | no | ron_Latn |
| Spanish | es | yes | yes | Stadthagen-Gonzalez | yes | spa_Latn |
| Tamil | ta | yes | yes | not inventoried | no | tam_Taml |
| Turkish | tr | yes | yes | not inventoried | no | tur_Latn |
| Vietnamese | vi | yes | yes | not inventoried | no | vie_Latn |

Cardiff's model can be tried zero-shot in other languages, but multilingual pretraining is not proof of supervised sentiment support. LLM capabilities and license vary by checkpoint. Pin exact downloadable package versions and check resource terms before distributing derived files.

### 3.4 Validation strategy

**Lexical:** Measure surface and lemma coverage; inspect sample matches, missing terms, translation collisions and sign reversals. Compare with native human norms on overlapping types after scale normalization, using MAE, Spearman correlation, and polarity agreement where cutoffs are justified. For a native-reader check use a random sample of ~50–100 types per language including a separately reported challenge set. Proposed exploratory gate: >= 60% eligible content-token coverage, >= 30 overlapping independently rated types, Spearman >= 0.60 and normalized MAE <= 0.35 on [-1,1]; interpret uncertainty and selection bias. If native validation is unavailable, report only coverage and provisional estimates, not accuracy. Do not merge incompatible norms without evidence.

**Contextual:** Use the Tuckute2024 English 1,000-sentence file as an external reference benchmark for positivity. First check a fixed estimator against `rating_valence_mean` by Spearman correlation (signed sentiment can be compared as a proxy); use MAE only for scores calibrated to the same 1–7 positivity target. If training a probe or calibrating thresholds, reserve an untouched test set (e.g. 80/20 split with fixed seed and group near duplicates; CV on training only). Do not use fMRI responses in the annotation or model choice. For the optional probe compare constant train-mean, bag-of-words Ridge, and frozen embedding Ridge; report held-out MAE, Spearman, and uncertainty. A good English score does not establish multilingual transfer.

Create a separate Study I audit: aim for 20–30 sentences/segments per language (or all when fewer), two fluent raters where possible, randomized blind order, same rubric, separate fields for bipolar polarity, mixed/ambiguous content and Tuckute-style positivity if needed. Report interrater agreement (e.g. ICC for interval ratings with assumptions stated), absolute errors and rank correlation, subgroup errors and invalid/missing rates. Proposed initial gate for the bipolar score: Spearman >= 0.60 and MAE <= 0.35 on [-1,1] against the independent human reference, plus >= 90% valid outputs; for positivity, compare against mean baseline in MAE and report rank correlation, not an arbitrary bipolar threshold. Small samples and confidence intervals matter. No fluent annotator = unvalidated. Challenge cases: negation, dialogue, quoted threats, sarcasm, polysemy, mixed sentiment and translation drift. Cross-method agreement is diagnostic, not gold evidence. If estimates lack acceptable coverage/quality or discriminative variance, exclude the feature from confirmatory analysis and retain findings as exploratory/negative results.

## 4. Representation and temporal alignment

Maintain raw source files unchanged. Proposed derived tables:

- `source_rows`: language, passage ID, source_row, raw_text, start, end, in_scanned_window, char_start/end.
- `linguistic_words`: language, passage ID, sentence_id, word_id, surface, lemma, UPOS, parser ID/revision, approximate start/end, mapping_status.
- `word_source_links`: word_id, source_row, mapping relation, shared-span flag.
- `lexical_valence`: word_id, source lexicon/version, matched_form, match_method, raw score, normalized score, status, collision count.
- `contextual_valence`: sentence/segment ID, original source rows, start/end, model/version, text variant, probabilities or rating, scale, status, optional translated text.
- `tr_features`: language, passage, TR index 0–129, start/end, counts, POS proportions, lexical valence and coverage, contextual proxy and coverage, missing masks.

Use the upstream boundary convention: bins (0,2], (2,4], ..., (258,260]; assign by last linked source offset for a linguistic word. Counts are zero for no assigned words, proportions/mean valence are missing when denominator is zero. Keep unassigned counts visible. For valence report the mean among scored words, mean absolute valence as a separate optional feature, and coverage; do not impute unknown values as neutral. For contextual scoring, use sentence-end assignment as a conservative primary temporal event (sentence scores are only available once it has been heard); a duration-overlap representation or fixed causal rolling window is a sensitivity analysis, not a word-level emotion label. Whole-sentence contextual labels and bidirectional POS annotations can use future words within a sentence: document this as offline analysis; use prefix/causal context for prospective timing questions. Do not cross held-out fold boundaries with contextual predictors when evaluating strict temporal generalization. Fit imputation, scaling, calibration and feature/model selection on training data only when fitting neural models. Use the same folds and stimulus alignment as the reproduction; retain an explicit boundary/missingness policy. Avoid applying an additional six-second shift to already shifted fMRI data.

## 5. Subsequent research (not executed in this milestone)

First validate annotations without looking at brain responses. Then inspect global distributions and TR trajectories, coverage, between-method sensitivity and relationships with lexical frequency/word rate. Only after reproducing the baseline, use existing WITHIN/ACROSS held-out predictions or rerun equivalent splits to explore associations between linguistic properties and encoding. Potential follow-ups: feature-only encoding vs. nuisance-only baseline, incremental held-out improvement when adding POS or valence to nuisance features, and cross-lingual transfer with a fixed set of qualified languages. Distinguish predictivity of BOLD from explanation of cross-language transfer; neither implies causation. Avoid treating the two participants hearing the same passage as two independent text samples. Control for word rate, frequency, duration, signal reliability, passage identity, and resource coverage as feasible. Study I has one passage per language and only two participants per language; the paper reports different passages for Afrikaans, Dutch and French, so even Romance-only comparisons have a content confound. With 12 languages, global regressions must remain parsimonious and exploratory. Temporal autocorrelation requires blocked CV and appropriate block/circular-shift nulls, not IID random permutation of TRs. Report multiple-testing policy, effect sizes and uncertainty. Do not select annotation methods based on strongest fMRI association.

## 6. Experiment log and delivery plan

Proposed repository additions (not created in the archive):

```text
notebooks/study_i_pos_annotation.ipynb
notebooks/study_i_valence_annotation.ipynb
notebooks/study_i_linguistic_annotation_validation.ipynb
annotations/study_i/       # versioned derived outputs or manifests, subject to licenses
docs/study_i_pos_valence_methodology.md
```

For every experiment ID, record date, input checksum, language/subset, method/revision, dependency versions, parameters, sample seed, output artifacts, coverage, reference size, metrics, errors with examples, decision and rationale. Store failed attempts and avoid overwriting them. Suggested status vocabulary: `planned`, `execution_failed`, `alignment_failed`, `coverage_failed`, `validation_failed`, `unvalidated`, `provisional`, `accepted`. No method is accepted solely on claimed language support.

| Experiment | Status now | Next action |
|---|---|---|
| DATA-01 | Completed archive audit | Confirm cutoffs with audio only if needed |
| POS-0–4 | Planned | Pilot Stanza vs. baselines and UDPipe |
| VAL-0–3 | Planned | Acquire permitted lexical resources, compare coverage and human norms |
| VAL-4–7 | Planned | Test contextual proxies on external English benchmark and native Study I samples |
| TR-01 | Planned | Validate mapping and generate 130-bin feature tables |
| BRAIN-01 | Deferred | Run after annotation quality gates and reproduction |

**Decisions requiring team agreement:** pilot languages, acceptance thresholds, available fluent reviewers, resource versions/licenses, whether to pursue LLM and embedding-regression alternatives, and the final contextual construct/rubric. No model runs, accuracy results or generated labels are claimed. No source ZIP files were changed.

## References and resources

- de Varda et al. (2025 preprint; 2026 expanded paper). [Preprint](https://doi.org/10.1101/2025.02.01.636044); [published article](https://doi.org/10.1038/s41593-026-02523-6); [code/data](https://github.com/Andrea-de-Varda/multilingual-models-brain).
- Qi et al. (2020). [Stanza: A Python NLP toolkit](https://aclanthology.org/2020.acl-demos.14/); [models](https://stanfordnlp.github.io/stanza/available_models.html); [benchmarks](https://stanfordnlp.github.io/stanza/performance.html); [UPOS](https://universaldependencies.org/u/pos/).
- [UDPipe 2 UD 2.15 model inventory](https://b2find.eudat.eu/dataset/73a8b1bf-6bb2-5d5d-baaa-d7c2afdb0f05).
- Mohammad (2018). [Obtaining reliable human ratings of valence, arousal, and dominance](https://aclanthology.org/P18-1017/); [NRC VAD downloads and translated v1 resource](https://mail.saifmohammad.com/WebPages/nrc-vad.html).
- [FAN French norms](https://pubmed.ncbi.nlm.nih.gov/24366716/); [Spanish norms](https://pubmed.ncbi.nlm.nih.gov/26850056/); [Dutch norms](https://pubmed.ncbi.nlm.nih.gov/22956359/).
- [Cardiff XLM-T sentiment model card](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment); [NLLB distilled 600M model card](https://huggingface.co/facebook/nllb-200-distilled-600M).
- Tuckute et al. (2024). [Driving and suppressing the human language network](https://doi.org/10.1038/s41562-023-01783-7); [supplementary information, SI 22, valence questionnaire](https://static1.squarespace.com/static/64c800a2f333f04f50bf2020/t/66f46fe940097d1e780f8ed4/1727295476740/Tuckute_et_al_2024_NatHumBeh_SI.pdf#page=61). Questionnaire wording retrieved from indexed text; PDF screenshot could not be retrieved.
- Local inputs: `project.zip`, `notite_deadline_3_decembrie.md`, `preliminary_plan_roadmap_v2.md`, `2025.02.01.636044v2.full.pdf`.
