"""Study I: timestamped syntax and resource-attested cognates, RO/FR/ES.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def find_repository():
    for candidate in (ROOT.parent, ROOT.parent / "multilingual-models-brain"):
        if all((candidate / "transcribed" / f"{lang}.csv").is_file()
               for lang in ("ro", "fr", "es")):
            return candidate
    raise FileNotFoundError(
        "Study I transcripts not found. Put this folder inside the repository "
        "or beside multilingual-models-brain/."
    )


def find_cognet(repository):
    override = os.environ.get("COGNET_V2_PATH")
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"COGNET_V2_PATH does not point to a file: {path}")
        return path
    for path in (
        repository / "resources" / "CogNet" / "CogNet-v2.0.zip",
        repository.parent / "resources" / "CogNet" / "CogNet-v2.0.zip",
    ):
        if path.is_file():
            return path
    raise FileNotFoundError(
        "CogNet-v2.0.zip not found. Set COGNET_V2_PATH to the local archive."
    )


REPOSITORY = find_repository()
LANGS = {"ro": "ron", "fr": "fra", "es": "spa"}
CONTENT = {"NOUN", "VERB", "ADJ", "ADV"}
SUBORDINATE = {"acl", "advcl", "ccomp", "xcomp", "csubj"}


def normalize(text):
    return unicodedata.normalize("NFC", text.strip().casefold()).translate(
        str.maketrans({"ş": "ș", "ţ": "ț"}))


def tr_index(end):
    if not math.isfinite(end) or not 0 <= end <= 260:
        raise ValueError(f"Invalid event time: {end}")
    return min(int(end // 2), 129)  


def avg(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def ratio(n, d):
    return n / d if d else None


def pos_matches(word, candidates):
    synset_pos = {"NOUN": "n", "PROPN": "n", "VERB": "v", "AUX": "v", "ADJ": "a", "ADV": "r"}.get(word["upos"])
    return any(concept.startswith(synset_pos) for _, concept in candidates) if synset_pos else False


def depth(word_id, heads):
    visited = set()
    steps = 0
    while heads[word_id] != 0:
        if word_id in visited:
            raise ValueError("Cycle in dependency tree")
        visited.add(word_id)
        word_id = heads[word_id]
        steps += 1
    return steps


def write(name, rows):
    if not rows:
        raise ValueError(f"No rows for {name}")
    with (ROOT / "outputs" / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_language(lang):
    import stanza
    path = REPOSITORY / "transcribed" / f"{lang}.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle))
    rows, parts, offset = [], [], 0
    for row_id, row in enumerate(source):
        start, end = float(row["start"]), float(row["end"])
        if not all(map(math.isfinite, (start, end))) or start < 0 or end < start:
            raise ValueError(f"Invalid timestamp: {lang}:{row_id}")
        if end > 260 or not row["text"].strip():
            continue
        text = row["text"].strip()
        rows.append(dict(source_row_id=row_id, start=start, end=end,
                         char_start=offset, char_end=offset + len(text), text=text))
        parts.append(text)
        offset += len(text) + 1
    text = " ".join(parts)
    processors = "tokenize,pos,lemma,depparse" if lang == "ro" else "tokenize,mwt,pos,lemma,depparse"
    pipeline = stanza.Pipeline(lang=lang, processors=processors,
                               use_gpu=False, verbose=False)
    doc = pipeline(text)
    words, sentences, covered = [], [], set()
    for sid, sentence in enumerate(doc.sentences):
        heads = {w.id: w.head for w in sentence.words}
        lexical = [w for w in sentence.words
                   if w.upos not in {"PUNCT", "SYM", "X"} and any(c.isalpha() for c in w.text)]
        ranks = {w.id: i for i, w in enumerate(lexical)}
        timing = {}
        for token in sentence.tokens:
            links = [r for r in rows if r["char_start"] < token.end_char
                     and r["char_end"] > token.start_char]
            if not links:
                raise ValueError(f"Unmapped token {lang}:{token.text}")
            for r in links:
                covered.update(range(max(r["char_start"], token.start_char),
                                     min(r["char_end"], token.end_char)))
            for w in token.words:
                timing[w.id] = (min(r["start"] for r in links), max(r["end"] for r in links),
                                ";".join(str(r["source_row_id"]) for r in links),
                                len(token.words) > 1 or len(links) > 1 or
                                token.start_char != links[0]["char_start"] or
                                token.end_char != links[0]["char_end"])
        sentence_words = []
        for w in lexical:
            start, end, links, approximate = timing[w.id]
            distance = abs(ranks[w.id] - ranks[w.head]) if w.head in ranks else None
            lemma = normalize(w.lemma or "")
            item = dict(language_code=lang, sentence_id=sid, word_id=w.id,
                        source_row_ids=links, text=w.text, lemma=lemma, upos=w.upos,
                        head=w.head, deprel=w.deprel, start=start, end=end,
                        tr_index=tr_index(end), approximate_timing=approximate,
                        valid_lemma=bool(lemma and any(c.isalpha() for c in lemma)),
                        content_word=w.upos in CONTENT, dependency_distance=distance,
                        tree_depth=depth(w.id, heads),
                        edge_end=max(end, timing[w.head][1]) if distance is not None else None)
            words.append(item)
            sentence_words.append(item)
        if sentence_words:
            sentences.append(dict(language_code=lang, sentence_id=sid, text=sentence.text,
                start=min(v[0] for v in timing.values()), end=max(v[1] for v in timing.values()),
                lexical_words=len(sentence_words),
                mean_dependency_distance=avg([w["dependency_distance"] for w in sentence_words]),
                max_tree_depth=max(w["tree_depth"] for w in sentence_words),
                subordinate_relations=sum(w["deprel"].split(":")[0] in SUBORDINATE for w in sentence_words),
                final_sentence=sid == len(doc.sentences)-1))
    expected = {i for i, c in enumerate(text) if not c.isspace()}
    assert expected <= covered, f"Unmapped source characters in {lang}"
    audit = dict(language_code=lang, original_rows=len(source), eligible_source_rows=len(rows),
                 parsed_lexical_words=len(words), sentences=len(sentences),
                 source_character_coverage=ratio(len(expected & covered), len(expected)),
                 approximate_timing_words=sum(w["approximate_timing"] for w in words),
                 transcript_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return words, sentences, audit


def load_cognates(words):
    vocab = {l: {w["lemma"] for w in words if w["language_code"] == l and w["valid_lemma"]}
             for l in LANGS}
    reverse = {v: k for k, v in LANGS.items()}
    present, matches = defaultdict(set), defaultdict(set)
    path = find_cognet(REPOSITORY)
    with zipfile.ZipFile(path) as archive:
        with io.TextIOWrapper(archive.open("CogNet-v2.0.tsv"), encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                for a, b in (("1", "2"), ("2", "1")):
                    lang = reverse.get(row[f"lang {a}"])
                    if lang is None:
                        continue
                    lemma = normalize(row[f"word {a}"])
                    if lemma not in vocab[lang]:
                        continue
                    present[lang].add(lemma)
                    target = reverse.get(row[f"lang {b}"])
                    if target and target != lang:
                        matches[lang, target, lemma].add((normalize(row[f"word {b}"]), row["concept id"]))
    return vocab, present, matches, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import torch
    import stanza
    torch.set_num_threads(4)
    (ROOT / "outputs").mkdir(exist_ok=True)
    words, sentences, audits = [], [], []
    for lang in LANGS:
        print(f"Parsing {lang}...", flush=True)
        w, s, a = parse_language(lang)
        words.extend(w); sentences.extend(s); audits.append(a)
        print(a, flush=True)
    write("word_syntax.csv", words)
    write("sentence_syntax.csv", sentences)
    write("alignment_audit.csv", audits)
    print("Scanning CogNet v2...", flush=True)
    vocab, present, matches, digest = load_cognates(words)
    summaries, temporal, evidence, cognate_words = [], [], [], []
    for lang in LANGS:
        for target in LANGS:
            if target == lang:
                continue
            eligible = [w for w in words if w["language_code"] == lang and w["valid_lemma"]]
            for w in eligible:
                candidates = matches.get((lang, target, w["lemma"]), ())
                cognate_words.append(dict(language_code=lang,target_language=target,
                    sentence_id=w["sentence_id"],word_id=w["word_id"],lemma=w["lemma"],upos=w["upos"],
                    start=w["start"],end=w["end"],tr_index=w["tr_index"],
                    resource_present=w["lemma"] in present[lang],matched=bool(candidates),
                    pos_compatible_match=pos_matches(w,candidates)))
            for scope in ("all_lexical", "content"):
                selected = [w for w in eligible if scope == "all_lexical" or w["content_word"]]
                types = {w["lemma"] for w in selected}
                hit = lambda lemma: bool(matches.get((lang, target, lemma)))
                shared = lambda lemma: any(t in vocab[target] for t, _ in matches.get((lang, target, lemma), ()))
                summaries.append(dict(language_code=lang, target_language=target, scope=scope,
                    valid_tokens=len(selected), valid_types=len(types),
                    matched_tokens=sum(hit(w["lemma"]) for w in selected),
                    pos_compatible_token_density=ratio(sum(pos_matches(w,matches.get((lang,target,w["lemma"]),())) for w in selected),len(selected)),
                    token_density=ratio(sum(hit(w["lemma"]) for w in selected), len(selected)),
                    type_density=ratio(sum(hit(t) for t in types), len(types)),
                    resource_presence_tokens=ratio(sum(w["lemma"] in present[lang] for w in selected), len(selected)),
                    shared_passage_token_density=ratio(sum(shared(w["lemma"]) for w in selected), len(selected))))
            for i in range(130):
                window = [w for w in eligible if w["tr_index"] == i]
                temporal.append(dict(language_code=lang, target_language=target, tr_index=i,
                    tr_start=2*i, tr_end=2*i+2, valid_tokens=len(window),
                    matched_tokens=sum(bool(matches.get((lang, target, w["lemma"]))) for w in window),
                    token_density=ratio(sum(bool(matches.get((lang, target, w["lemma"]))) for w in window),len(window)),
                    resource_presence=ratio(sum(w["lemma"] in present[lang] for w in window),len(window))))
            for lemma in sorted(vocab[lang]):
                for t, concept in sorted(matches.get((lang, target, lemma), ())):
                    evidence.append(dict(language_code=lang,target_language=target,lemma=lemma,
                        target_lemma=t,concept_id=concept,target_in_passage=t in vocab[target],
                        review_status="not_reviewed"))
    write("cognate_summary.csv", summaries)
    write("word_cognates.csv", cognate_words)
    write("temporal_cognates.csv", temporal)
    write("cognate_matches_for_review.csv", evidence)
    syntax = []
    for lang in LANGS:
        for i in range(130):
            ws = [w for w in words if w["language_code"] == lang and w["tr_index"] == i]
            edges = [w for w in words if w["language_code"] == lang and w["edge_end"] is not None and tr_index(w["edge_end"]) == i]
            ss = [s for s in sentences if s["language_code"] == lang and tr_index(s["end"]) == i]
            syntax.append(dict(language_code=lang,tr_index=i,tr_start=2*i,tr_end=2*i+2,
                lexical_words=len(ws), completed_edges=len(edges),
                mean_completed_dependency_distance=avg([w["dependency_distance"] for w in edges]),
                completed_sentences=len(ss),mean_completed_sentence_length=avg([s["lexical_words"] for s in ss]),
                mean_completed_max_depth=avg([s["max_tree_depth"] for s in ss])))
    assert len(syntax) == 390 and len(temporal) == 780
    assert sum(r["lexical_words"] for r in syntax) == len(words)
    write("temporal_syntax.csv", syntax)
    metadata = dict(stanza_version=stanza.__version__, torch_version=torch.__version__,
        cognet_sha256=digest, languages=list(LANGS), scan_seconds=260, tr_seconds=2,
        interpretation="Retrospective full-sentence parses; no HRF convolution, neural fitting or human validation.")
    (ROOT / "outputs" / "run_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print("Finished. All outputs saved.", flush=True)


if __name__ == "__main__":
    main()