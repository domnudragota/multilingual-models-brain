"""Summaries, figures and unannotated review samples from extracted CSV files."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
w = pd.read_csv(OUT / 'word_syntax.csv')
s = pd.read_csv(OUT / 'sentence_syntax.csv')
c = pd.read_csv(OUT / 'cognate_summary.csv')
t = pd.read_csv(OUT / 'temporal_syntax.csv')
summary = s.groupby('language_code').agg(
    sentences=('sentence_id','size'), lexical_words=('lexical_words','sum'),
    mean_sentence_length=('lexical_words','mean'),
    sentence_mean_dependency_distance=('mean_dependency_distance','mean'),
    mean_max_depth=('max_tree_depth','mean'))
summary['edge_weighted_dependency_distance'] = w.groupby('language_code').dependency_distance.mean()
summary.to_csv(OUT / 'syntax_summary.csv')

fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
for ax, lang in zip(axes, ('ro','fr','es')):
    part = t[t.language_code == lang]
    ax.plot(part.tr_start + 1, part.mean_completed_dependency_distance, linewidth=1)
    ax.set_ylabel(f'{lang}: distance')
    ax.grid(alpha=.2)
axes[-1].set_xlabel('Time (seconds); dependencies assigned when both words have ended')
fig.suptitle('Retrospective syntactic features in two-second intervals')
fig.tight_layout()
fig.savefig(OUT / 'temporal_syntax.png', dpi=160)
plt.close(fig)

part = c[c.scope == 'content'].copy()
labels = part.language_code + ' to ' + part.target_language
fig, ax = plt.subplots(figsize=(9,4))
x = list(range(len(part)))
ax.bar([i-.18 for i in x], part.token_density, width=.36, label='Lemma match')
ax.bar([i+.18 for i in x], part.pos_compatible_token_density, width=.36, label='POS-compatible match')
ax.set_xticks(x, labels)
ax.set_ylabel('Fraction of content-word tokens')
ax.set_ylim(0,1)
ax.set_title('CogNet-attested matches: not human-validated cognate density')
ax.legend()
fig.tight_layout()
fig.savefig(OUT / 'cognate_density.png', dpi=160)
plt.close(fig)

evidence = pd.read_csv(OUT / 'cognate_matches_for_review.csv')
sample = evidence.groupby(['language_code','target_language'],group_keys=False).sample(n=10,random_state=17)
sample.drop(columns=['review_status', 'reviewer_notes', 'reviewer'], errors='ignore').to_csv(
    OUT / 'cognate_review_sample_60.csv', index=False)
sample = s.groupby('language_code',group_keys=False).sample(n=5,random_state=17)
sample['segmentation_correct'] = ''
sample.to_csv(OUT / 'syntax_review_sample_15.csv',index=False)

assert len(t) == 390 and not t.duplicated(['language_code','tr_index']).any()
assert t.lexical_words.sum() == len(w)
assert t.completed_edges.sum() == w.dependency_distance.notna().sum()
assert t.completed_sentences.sum() == len(s)
for r in c.itertuples():
    assert 0 <= r.pos_compatible_token_density <= r.token_density <= r.resource_presence_tokens <= 1
    assert 0 <= r.shared_passage_token_density <= r.token_density
print(summary.round(3).to_string())
print(c.to_string(index=False))
print('Output conservation and density checks passed.')