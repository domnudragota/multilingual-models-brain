from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

CONTENT_UPOS = {"NOUN", "VERB", "ADJ", "ADV"}


def load_brysbaert_norms(norms_path: Path) -> Dict[str, float]:
    """
    Load Brysbaert et al. (2014) concreteness ratings into a {word: Conc.M} dict.
    Supports .csv, tab-delimited .txt, and .xlsx files.
    """
    suffix = norms_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        norms_df = pd.read_excel(norms_path)
    else:
        norms_df = pd.read_csv(norms_path, sep=None, engine="python")

    # Exclude two-word bigrams if the Bigram indicator column is present
    if "Bigram" in norms_df.columns:
        norms_df = norms_df[norms_df["Bigram"] == 0]

    norms_df = norms_df.dropna(subset=["Word", "Conc.M"])
    norms_df["Word"] = norms_df["Word"].astype(str).str.strip().str.lower()
    return dict(zip(norms_df["Word"], norms_df["Conc.M"].astype(float)))


def compute_word_concreteness(
    df: pd.DataFrame,
    norms: Dict[str, float],
) -> pd.DataFrame:
    """
    Map content words to Brysbaert concreteness ratings (1-5 scale) and normalize
    to [0, 1] using theoretical scale bounds: (score - 1.0) / 4.0.
    """
    out = df.copy()
    is_content = []
    conc_raw = []

    for row in out.itertuples(index=False):
        if not row.is_word or row.upos not in CONTENT_UPOS:
            is_content.append(False)
            conc_raw.append(np.nan)
            continue

        is_content.append(True)
        lem = (row.lemma or "").lower()
        tok = (row.clean_token or "").lower()

        # Prefer dictionary lemma match; fall back to surface token
        if lem in norms:
            conc_raw.append(norms[lem])
        elif tok in norms:
            conc_raw.append(norms[tok])
        else:
            conc_raw.append(np.nan)

    out["is_content_word"] = is_content
    out["conc_raw"] = conc_raw
    out["conc_norm"] = (out["conc_raw"] - 1.0) / 4.0

    # Within-passage z-score across matched content words
    mean_val = out["conc_raw"].mean()
    std_val = out["conc_raw"].std()
    if pd.notna(std_val) and std_val > 0:
        out["conc_zscore"] = (out["conc_raw"] - mean_val) / std_val
    else:
        out["conc_zscore"] = np.nan

    return out


def summarize_passage_concreteness(df: pd.DataFrame) -> Dict[str, float]:
    """Compute passage-level concreteness coverage and distribution metrics."""
    content_df = df[df["is_content_word"]]
    matched = content_df["conc_raw"].dropna()

    n_content = len(content_df)
    n_matched = len(matched)

    return {
        "content_word_count": n_content,
        "concreteness_matched_count": n_matched,
        "concreteness_coverage": n_matched / n_content if n_content else float("nan"),
        "conc_raw_mean": float(matched.mean()) if n_matched else float("nan"),
        "conc_raw_sd": float(matched.std()) if n_matched else float("nan"),
        "conc_norm_mean": float(content_df["conc_norm"].dropna().mean()) if n_matched else float("nan"),
        "conc_norm_sd": float(content_df["conc_norm"].dropna().std()) if n_matched else float("nan"),
        # Proportion of high-concrete (>= 3.5 on 1-5 scale) vs. abstract (<= 2.5) content words
        "pct_high_concrete": float((matched >= 3.5).mean()) if n_matched else float("nan"),
        "pct_abstract": float((matched <= 2.5).mean()) if n_matched else float("nan"),
    }