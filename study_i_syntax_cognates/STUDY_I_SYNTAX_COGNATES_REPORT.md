### Syntactic complexity and cognate density

**Objective and implementation.** This segmentn extends the initial Romanian, French and Spanish pilot into a reproducible feature extraction pipeline. The focus is on producing timestamped linguistic measurements for later brain-encoding experiments. The current analysis does not test their relationship with fMRI responses.

**Syntactic features.** We retained transcript entries entirely within the first 260 seconds and reconstructed the text for Stanza sentence segmentation, lemmatization and dependency parsing. Parser tokens were linked back to source timestamps using character offsets. All non-whitespace source characters were covered by this mapping, although this is an alignment check rather than a measure of parsing accuracy. Expanded contractions and other split or merged tokens retain approximate source timing.

The extracted measures are sentence length, mean dependency distance and maximum dependency-tree depth. Dependency distance counts lexical-word positions, excluding punctuation and root edges; depth counts links to the sentence root. Sentence-level results were:

| Measurement | Romanian | French | Spanish |
|---|---:|---:|---:|
| Parsed lexical words | 664 | 781 | 591 |
| Segmented sentences | 50 | 67 | 39 |
| Mean sentence length | 13.28 | 11.66 | 15.15 |
| Mean dependency distance, averaged over sentences | 2.03 | 2.07 | 2.15 |
| Mean maximum tree depth | 3.48 | 3.13 | 3.72 |

Averaging over dependency edges instead of sentences gives distances of 2.33, 2.25 and 2.31 respectively. The change in ordering shows that the weighting scheme matters. These results also differ from the December pilot because the analysis now restricts the stimulus to 260 seconds and removes punctuation from the distance calculation. Counts refer to parser words, not the source entries counted in the lexical EDA.

**Cognate lookup.** We implemented directional token- and type-level lookup against [CogNet v2](https://github.com/kbatsuren/CogNet), an automatically constructed cognate resource described by [Batsuren et al. (2019)](https://aclanthology.org/P19-1302/). A token is matched when its normalized lemma has a recorded partner in the comparison language. The denominator includes all eligible source tokens, including unmatched ones. Repeated occurrences contribute to token density, while distinct lemmas contribute to type density. The target partner need not appear in the other passage; an additional measure explicitly requires that occurrence.

For content words (nouns, verbs, adjectives and adverbs), the observed token match rates were:

| Direction | Lemma lookup | With compatible concept POS |
|---|---:|---:|
| Romanian to French | 41.9% | 37.3% |
| Romanian to Spanish | 41.0% | 37.6% |
| French to Romanian | 60.7% | 51.9% |
| French to Spanish | 70.5% | 62.6% |
| Spanish to Romanian | 55.3% | 55.3% |
| Spanish to French | 70.4% | 68.9% |

The POS restriction reduces matches caused by incompatible grammatical categories, but does not resolve word sense. Resource presence is also uneven: 56.3% of Romanian content-word tokens, 86.1% of French and 93.8% of Spanish have lemmas appearing somewhere in CogNet. These figures describe database presence, not recall. Consequently, the match rates should not be interpreted as validated cognate prevalence or as evidence that one language is intrinsically more similar to another.

**Temporal outputs and limitations.** The pipeline produces 390 two-second syntactic observations and 780 directional cognate observations, with missing values retained where no eligible event occurs. Dependency edges are assigned when both words have ended, and sentence summaries at sentence end. Parsing nevertheless uses complete sentence context, so the resulting features are retrospective rather than incremental measures of processing difficulty. No haemodynamic transformation or neural prediction has been performed.
\
Transcription errors, approximate timing, a potentially truncated final sentence and unequal parser/resource coverage remain limitations. French also uses a different narrative. The next step is to adjudicate the flagged annotations and agree on sense and token-selection rules before integrating the features into the temporal encoding pipeline.
