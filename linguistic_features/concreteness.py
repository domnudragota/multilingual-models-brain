from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import stanza
import torch
from scipy.stats import pearsonr, spearmanr
from simalign import SentenceAligner
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

CONTENT_UPOS = {"NOUN", "VERB", "ADJ", "ADV"}

NLLB_LANG_CODES: Dict[str, str] = {
    "af": "afr_Latn",
    "nl": "nld_Latn",
    "en": "eng_Latn",
    "fa": "pes_Arab",
    "fr": "fra_Latn",
    "lt": "lit_Latn",
    "mr": "mar_Deva",
    "no": "nob_Latn",
    "ro": "ron_Latn",
    "es": "spa_Latn",
    "ta": "tam_Taml",
    "tr": "tur_Latn",
    "vi": "vie_Latn",
}


def load_brysbaert_norms(
    norms_path: Path,
    word_col: str,
    score_col: str,
) -> Dict[str, float]:
    """Load Brysbaert concreteness ratings into a lowercase {word: mean_rating} dict."""
    if norms_path.suffix.lower() in {".xlsx", ".xls"}:
        norms_df = pd.read_excel(norms_path)
    else:
        norms_df = pd.read_csv(norms_path)

    if "Bigram" in norms_df.columns:
        norms_df = norms_df[norms_df["Bigram"] == 0]

    norms_df = norms_df.dropna(subset=[word_col, score_col])
    words = norms_df[word_col].astype(str).str.strip().str.lower()
    scores = norms_df[score_col].astype(float)
    return dict(zip(words, scores))


def _normalize_ratings(
    raw_series: pd.Series, scale_min: float = 1.0, scale_max: float = 5.0
) -> tuple[pd.Series, pd.Series]:
    """Return min-max [0, 1] normalized series and within-passage z-score series."""
    norm = (raw_series - scale_min) / (scale_max - scale_min)
    mean_val = raw_series.mean()
    std_val = raw_series.std()
    if pd.notna(std_val) and std_val > 0:
        zscore = (raw_series - mean_val) / std_val
    else:
        zscore = pd.Series(np.nan, index=raw_series.index)
    return norm, zscore


def compute_word_concreteness_native(
    df: pd.DataFrame,
    norms: Dict[str, float],
    scale_min: float = 1.0,
    scale_max: float = 5.0,
    prefix: str = "conc",
) -> pd.DataFrame:
    """Map content words directly to native-language concreteness norms."""
    out = df.copy()
    out["is_content_word"] = out["is_word"] & out["upos"].isin(CONTENT_UPOS)

    raw_scores = []
    for row in out.itertuples(index=False):
        if not row.is_content_word:
            raw_scores.append(np.nan)
            continue
        lem = (row.lemma or "").lower()
        tok = (row.clean_token or "").lower()
        if lem in norms:
            raw_scores.append(norms[lem])
        elif tok in norms:
            raw_scores.append(norms[tok])
        else:
            raw_scores.append(np.nan)

    raw_col = f"{prefix}_raw"
    out[raw_col] = raw_scores
    out[f"{prefix}_norm"], out[f"{prefix}_zscore"] = _normalize_ratings(
        out[raw_col], scale_min=scale_min, scale_max=scale_max
    )
    return out


def compute_word_concreteness_translated(
    df: pd.DataFrame,
    en_norms: Dict[str, float],
    src_lang: str,
    nllb_model_name: str = "facebook/nllb-200-distilled-600M",
    align_model_name: str = "bert",
    prefix: str = "conc_trans",
) -> pd.DataFrame:
    """
    Translate sentences to English via NLLB-200, align source tokens to English
    tokens via SimAlign (itermax), lemmatize English output with Stanza, and
    project Brysbaert English ratings back to source content words.
    """
    if src_lang not in NLLB_LANG_CODES:
        raise ValueError(f"Unsupported NLLB language code for '{src_lang}'.")

    out = df.copy()
    out["is_content_word"] = out["is_word"] & out["upos"].isin(CONTENT_UPOS)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(
        nllb_model_name, src_lang=NLLB_LANG_CODES[src_lang]
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(nllb_model_name).to(device)
    model.eval()
    eng_bos_id = tokenizer.convert_tokens_to_ids(NLLB_LANG_CODES["en"])

    aligner = SentenceAligner(
        model=align_model_name, token_type="bpe", matching_methods="i"
    )
    nlp_en = stanza.Pipeline("en", processors="tokenize,pos,lemma", verbose=False)

    raw_scores = pd.Series(np.nan, index=out.index, dtype=float)
    aligned_en_words = pd.Series([None] * len(out), index=out.index, dtype="object")

    for _, sent_df in out[out["is_word"]].groupby("sentence_id", sort=True):
        row_indices = sent_df.index.tolist()
        src_words: List[str] = sent_df["clean_token"].tolist()
        if not src_words:
            continue
        # 1. CONTEXT: Translate the whole sentence at once
        # so NLLB-200 uses surrounding words to pick the right English meaning.
        sent_text = " ".join(src_words)
        inputs = tokenizer(sent_text, return_tensors="pt", truncation=True).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs, forced_bos_token_id=eng_bos_id, max_new_tokens=256
            )
        en_text = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
        if not en_text:
            continue

        # 2. FORM TRANSFORMATION (LEMMATIZATION): Run English Stanza on the
        # translated sentence to turn inflected forms ("coming") into base lemmas ("come")
        # and tag parts of speech (NOUN, VERB, ADJ, ADV).
        en_doc = nlp_en(en_text)
        en_tokens = [w for s in en_doc.sentences for w in s.words]
        if not en_tokens:
            continue
        en_words = [w.text for w in en_tokens]
        en_lemmas = [(w.lemma or w.text).lower() for w in en_tokens]

        # 3. WORD TRACKING: Align original word positions (s_idx) to English
        # word positions (e_idx) so we know which translated word belongs to which source word.
        pairs = aligner.get_word_aligns(src_words, en_words)["itermax"]
        src_to_en: Dict[int, List[int]] = defaultdict(list)
        for s_idx, e_idx in pairs:
            src_to_en[s_idx].append(e_idx)

        # 4. CONCRETENESS LOOKUP: Look up the English lemma in the Brysbaert dictionary
        # (ignoring function words) and average if one source word maps to multiple English words.
        for local_i, r_idx in enumerate(row_indices):
            if not out.loc[r_idx, "is_content_word"]:
                continue
            matched_idxs = src_to_en.get(local_i, [])
            if not matched_idxs:
                continue

            aligned_en_words.loc[r_idx] = ";".join(en_lemmas[j] for j in matched_idxs)
            scores = []
            for j in matched_idxs:
                if en_tokens[j].upos not in CONTENT_UPOS:
                    continue
                lem_j = en_lemmas[j]
                tok_j = en_words[j].lower()
                if lem_j in en_norms:
                    scores.append(en_norms[lem_j])
                elif tok_j in en_norms:
                    scores.append(en_norms[tok_j])

            if scores:
                raw_scores.loc[r_idx] = float(np.mean(scores))

    raw_col = f"{prefix}_raw"
    out[f"{prefix}_aligned_en"] = aligned_en_words
    out[raw_col] = raw_scores
    out[f"{prefix}_norm"], out[f"{prefix}_zscore"] = _normalize_ratings(out[raw_col])
    return out


def summarize_passage_concreteness(
    df: pd.DataFrame, prefix: str = "conc"
) -> Dict[str, float]:
    """Compute passage-level concreteness coverage and summary metrics for a prefix."""
    content_df = df[df["is_content_word"]]
    raw_col = f"{prefix}_raw"
    norm_col = f"{prefix}_norm"
    matched = content_df[raw_col].dropna()

    n_content = len(content_df)
    n_matched = len(matched)

    return {
        f"{prefix}_content_word_count": n_content,
        f"{prefix}_matched_count": n_matched,
        f"{prefix}_coverage": n_matched / n_content if n_content else float("nan"),
        f"{prefix}_raw_mean": float(matched.mean()) if n_matched else float("nan"),
        f"{prefix}_raw_sd": float(matched.std()) if n_matched else float("nan"),
        f"{prefix}_norm_mean": float(content_df[norm_col].dropna().mean()) if n_matched else float("nan"),
        f"{prefix}_norm_sd": float(content_df[norm_col].dropna().std()) if n_matched else float("nan"),
        f"{prefix}_pct_high_concrete": float((matched >= 3.5).mean()) if n_matched else float("nan"),
        f"{prefix}_pct_abstract": float((matched <= 2.5).mean()) if n_matched else float("nan"),
    }


def validate_translation_projection(
    df: pd.DataFrame,
    native_prefix: str = "conc",
    trans_prefix: str = "conc_trans",
) -> Dict[str, float]:
    """Evaluate agreement between native human norms and translated English norms."""
    content_df = df[df["is_content_word"]]
    both = content_df[[f"{native_prefix}_raw", f"{trans_prefix}_raw"]].dropna()
    n_both = len(both)

    if n_both < 3:
        return {
            "validation_overlap_count": n_both,
            "validation_pearson_r": float("nan"),
            "validation_pearson_p": float("nan"),
            "validation_spearman_rho": float("nan"),
            "validation_spearman_p": float("nan"),
            "validation_mae_raw": float("nan"),
        }

    nat_vals = both[f"{native_prefix}_raw"].to_numpy()
    tra_vals = both[f"{trans_prefix}_raw"].to_numpy()
    r_val, r_p = pearsonr(nat_vals, tra_vals)
    rho_val, rho_p = spearmanr(nat_vals, tra_vals)

    return {
        "validation_overlap_count": n_both,
        "validation_pearson_r": float(r_val),
        "validation_pearson_p": float(r_p),
        "validation_spearman_rho": float(rho_val),
        "validation_spearman_p": float(rho_p),
        "validation_mae_raw": float(np.mean(np.abs(nat_vals - tra_vals))),
    }