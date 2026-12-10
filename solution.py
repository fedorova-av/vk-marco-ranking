from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from io import TextIOWrapper
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.parse import unquote
from zipfile import BadZipFile, ZipFile

import numpy as np
from pymorphy3 import MorphAnalyzer


ARCHIVE_NAME = "search-project-vk-ir-hse-fall-2026.zip"
DOCS_NAME = "vkmarco-docs.tsv"
SEED = 42
VALIDATION_SIZE = 2000
ENCODERS = {
    "e5": ("intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3", 16),
    "bge": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", 8),
}
INPUT_NAMES = (
    DOCS_NAME, "vkmarco-doctrain-queries.tsv", "vkmarco-doceval-queries.tsv",
    "vkmarco-doctrain-qrels.tsv", "objects.csv", "sample_submission.csv",
)

LEXICAL_CACHE_VERSION = 1
NEURAL_CACHE_VERSION = 1
WORD_RE = re.compile(r"\w+")
CYRILLIC_RE = re.compile(r"[а-я]")
NUMBER_RE = re.compile(r"\d+")
NORMALIZE = str.maketrans({"ё": "е", "\u0301": None, "\u0300": None})
FEATURES = (
    "query_length", "title_length", "body_length", "url_length",
    "raw_title_coverage", "raw_body_coverage", "raw_url_coverage",
    "lemma_title_coverage", "lemma_body_coverage",
    "title_phrase", "body_phrase", "title_bigram_coverage", "body_bigram_coverage",
    "body_first_hit", "title_number_coverage", "title_number_conflict",
    "bm25", "bm25f", "bm25f_title", "bm25f_body",
    "bm25_scaled", "bm25f_scaled", "bm25_rank", "bm25f_rank", "hybrid",
)


@dataclass
class QueryGroup:
    query_id: int
    text: str
    document_ids: list[str]
    labels: list[int] | None
    object_ids: list[int] | None
    rows: slice


@dataclass
class RankingData:
    groups: list[QueryGroup]
    validation_ids: set[int]
    sample_ids: list[int]


@contextmanager
def open_input(source, name, binary=False):
    if source.is_dir():
        if binary:
            with (source / name).open("rb") as file:
                yield file
        else:
            with (source / name).open(encoding="utf-8-sig", newline="") as file:
                yield file
    else:
        with ZipFile(source) as archive, archive.open(name) as file:
            if binary:
                yield file
            else:
                with TextIOWrapper(file, encoding="utf-8-sig", newline="") as wrapper:
                    yield wrapper


def read_queries(source, name):
    with open_input(source, name) as file:
        return {
            int(query_id): query
            for query_id, query in (line.rstrip("\r\n").split("\t", 1) for line in file)
        }


def load_data(source, split_path):
    train = read_queries(source, "vkmarco-doctrain-queries.tsv")
    test = read_queries(source, "vkmarco-doceval-queries.tsv")
    qrels, objects = defaultdict(list), defaultdict(list)
    with open_input(source, "vkmarco-doctrain-qrels.tsv") as file:
        for line in file:
            query_id, _, doc_id, label = line.split()
            qrels[int(query_id)].append((doc_id, int(label)))
    with open_input(source, "objects.csv") as file:
        for row in csv.DictReader(file):
            objects[int(row["QueryId"])].append((int(row["ObjectId"]), row["DocumentId"]))
    with open_input(source, "sample_submission.csv") as file:
        sample = [int(row["ObjectId"]) for row in csv.DictReader(file)]

    if train.keys() != qrels.keys() or test.keys() != objects.keys() or train.keys() & test.keys():
        raise ValueError("Inconsistent query IDs in competition input.")
    with split_path.open(encoding="utf-8-sig", newline="") as file:
        validation = {int(row["QueryId"]) for row in csv.DictReader(file)}
    if len(validation) != VALIDATION_SIZE or not validation < train.keys():
        raise ValueError("Invalid validation query split.")

    groups, offset = [], 0
    for query_id in sorted(train.keys() | test.keys()):
        if query_id in train:
            documents, labels = map(list, zip(*sorted(qrels[query_id]), strict=True))
            text, object_ids = train[query_id], None
        else:
            object_ids, documents = map(list, zip(*sorted(objects[query_id]), strict=True))
            text, labels = test[query_id], None
        stop = offset + len(documents)
        groups.append(QueryGroup(query_id, text, documents, labels, object_ids, slice(offset, stop)))
        offset = stop
    return RankingData(groups, validation, sample)


def tokenize(text):
    return WORD_RE.findall(text.lower().translate(NORMALIZE))


@lru_cache(maxsize=1)
def morph_analyzer():
    return MorphAnalyzer()


@lru_cache(maxsize=300_000)
def lemma(token):
    if CYRILLIC_RE.search(token):
        return morph_analyzer().parse(token)[0].normal_form.replace("ё", "е")
    return token


def term_counts(field, query_vocabulary):
    hits = Counter()
    for token, count in field.items():
        term = lemma(token)
        if term in query_vocabulary:
            hits[term] += count
    return hits


def minmax(scores):
    low, high = float(np.min(scores)), float(np.max(scores))
    return (scores - low) / (high - low) if high > low else np.zeros_like(scores)


def relative_rank(scores):
    levels, inverse = np.unique(scores, return_inverse=True)
    return inverse / max(len(levels) - 1, 1)


def compute_features(source, data):
    groups = data.groups
    tokens = [tokenize(group.text) for group in groups]
    raw = [Counter(token for token in terms if len(token) > 1) for terms in tokens]
    lemmatized = [Counter(map(lemma, terms)) for terms in tokens]
    raw_vocab = set().union(*(set(query) for query in raw))
    lemma_vocab = set().union(*(set(query) for query in lemmatized))
    query_words = list(map(set, tokens))
    query_bigrams = [set(zip(terms, terms[1:])) for terms in tokens]
    phrases = [" " + " ".join(terms) + " " if terms else "" for terms in tokens]
    query_numbers = [set(NUMBER_RE.findall(group.text)) for group in groups]

    by_document = defaultdict(list)
    raw_tf, field_tf = [], []
    for index, group in enumerate(groups):
        count = len(group.document_ids)
        raw_tf.append(np.zeros((count, len(raw[index])), dtype=np.int32))
        field_tf.append(np.zeros((count, len(lemmatized[index]), 2), dtype=np.int32))
        for row, doc_id in enumerate(group.document_ids):
            by_document[doc_id.encode("ascii")].append((index, row))

    features = np.zeros((groups[-1].rows.stop, len(FEATURES)), dtype=np.float32)
    raw_lengths = np.zeros(len(features), dtype=np.int32)
    raw_df, lemma_df = Counter(), Counter()
    total_lengths = np.zeros(3, dtype=np.int64)
    unique_documents = len(by_document)
    processed = 0

    with open_input(source, DOCS_NAME, binary=True) as file:
        for line in file:
            delimiter = line.find(b"\t")
            if delimiter == -1:
                continue
            jobs = by_document.pop(line[:delimiter], None)
            if jobs is None:
                continue
            _, raw_url, title, body = line.rstrip(b"\r\n").split(b"\t", 3)
            title_text, body_text = title.decode("utf-8"), body.decode("utf-8")
            url = unquote(raw_url.decode("utf-8", errors="replace"))
            title_tokens, body_tokens = tokenize(title_text), tokenize(body_text)
            title_words, body_words, url_words = Counter(title_tokens), Counter(body_tokens), set(tokenize(url))
            raw_counts = title_words + body_words
            raw_length = sum(freq for term, freq in raw_counts.items() if len(term) > 1)
            title_lemmas, body_lemmas = term_counts(title_words, lemma_vocab), term_counts(body_words, lemma_vocab)
            raw_df.update(raw_counts.keys() & raw_vocab)
            lemma_df.update(title_lemmas.keys() | body_lemmas.keys())
            total_lengths += (raw_length, len(title_tokens), len(body_tokens))

            title_string, body_string = " " + " ".join(title_tokens) + " ", " " + " ".join(body_tokens) + " "
            title_bigrams = set(zip(title_tokens, title_tokens[1:]))
            body_bigrams = {(a, b) for a, b in zip(body_tokens, body_tokens[1:]) if a in raw_vocab and b in raw_vocab}
            title_numbers = set(NUMBER_RE.findall(title_text))

            for index, row in jobs:
                group = groups[index]
                position = group.rows.start + row
                words, lemmas, bigrams = query_words[index], lemmatized[index].keys(), query_bigrams[index]
                word_count, lemma_count, bigram_count = max(len(words), 1), max(len(lemmas), 1), max(len(bigrams), 1)
                first_hit = next((i for i, t in enumerate(body_tokens[:256]) if t in words), 256)
                numbers = query_numbers[index]
                features[position, :16] = (
                    len(tokens[index]), len(title_tokens), len(body_tokens), len(url),
                    len(words & title_words.keys()) / word_count,
                    len(words & body_words.keys()) / word_count,
                    len(words & url_words) / word_count,
                    len(lemmas & title_lemmas.keys()) / lemma_count,
                    len(lemmas & body_lemmas.keys()) / lemma_count,
                    bool(phrases[index] and phrases[index] in title_string),
                    bool(phrases[index] and phrases[index] in body_string),
                    len(bigrams & title_bigrams) / bigram_count,
                    len(bigrams & body_bigrams) / bigram_count,
                    first_hit,
                    len(numbers & title_numbers) / max(len(numbers), 1),
                    bool(numbers and title_numbers - numbers and numbers - title_numbers),
                )
                raw_lengths[position] = raw_length
                raw_tf[index][row] = [raw_counts[term] for term in raw[index]]
                field_tf[index][row] = [
                    (title_lemmas[term], body_lemmas[term]) for term in lemmatized[index]
                ] if lemmatized[index] else np.empty((0, 2), dtype=np.int32)

            processed += 1
            if processed % 25_000 == 0 or processed == unique_documents:
                print(f"{processed:,} / {unique_documents:,} documents", flush=True)
            if not by_document:
                break

    if by_document:
        raise ValueError(f"{len(by_document):,} candidate documents missing from the corpus.")

    average_lengths = np.maximum(total_lengths / unique_documents, 1e-9)
    for index, group in enumerate(groups):
        rows = group.rows
        raw_weights = idf_weights(raw[index], raw_df, unique_documents)
        lemma_weights = idf_weights(lemmatized[index], lemma_df, unique_documents)
        lengths = features[rows, 1:3] / average_lengths[1:]
        title_tf = 8 * field_tf[index][:, :, 0] / (0.5 + 0.5 * lengths[:, 0, None])
        body_tf = field_tf[index][:, :, 1] / (0.25 + 0.75 * lengths[:, 1, None])
        bm25 = bm25_score(
            raw_tf[index], raw_weights, 1.2 * (0.25 + 0.75 * raw_lengths[rows, None] / average_lengths[0])
        )
        bm25f = bm25_score(title_tf + body_tf, lemma_weights, 1.2)
        raw_scaled, field_scaled = minmax(bm25), minmax(bm25f)
        features[rows, 16:] = np.column_stack((
            bm25, bm25f, bm25_score(title_tf, lemma_weights, 1.2),
            bm25_score(body_tf, lemma_weights, 1.2), raw_scaled, field_scaled,
            relative_rank(bm25), relative_rank(bm25f), 0.25 * raw_scaled + 0.75 * field_scaled,
        ))
    return features


def idf_weights(query, document_frequency, total_documents):
    dfs = np.array([document_frequency[term] for term in query])
    return np.log1p((total_documents - dfs + 0.5) / (dfs + 0.5)) * list(query.values())


def bm25_score(tf, weights, norm):
    return (2.2 * tf * weights / (norm + tf)).sum(axis=1)


def cache_signature(*parts):
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def input_fingerprint(source):
    if source.is_dir():
        files = []
        for name in INPUT_NAMES:
            info = (source / name).stat()
            files.append((name, info.st_size, info.st_mtime_ns))
        return cache_signature(source.resolve(), files)

    with ZipFile(source) as archive:
        members = [archive.getinfo(name) for name in INPUT_NAMES]
        return cache_signature([(info.filename, info.file_size, info.CRC) for info in members])


def read_cache(path, signature, key, shape):
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as cache:
                if cache["signature"].item() == signature:
                    values = cache[key]
                    if values.shape == shape and values.dtype == np.float32:
                        return values
        except (OSError, ValueError, KeyError, BadZipFile):
            pass
    return None


def write_cache(path, signature, **arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
    try:
        np.savez(temporary, signature=signature, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def lexical_cache_signature(source):
    return cache_signature(input_fingerprint(source), LEXICAL_CACHE_VERSION, FEATURES)


def neural_cache_signature(source_fingerprint, validation_ids, encoder):
    return cache_signature(
        source_fingerprint, NEURAL_CACHE_VERSION, encoder, ENCODERS[encoder],
        sorted(validation_ids),
    )


def load_features(source, data, cache_path):
    signature = lexical_cache_signature(source)
    shape = (data.groups[-1].rows.stop, len(FEATURES))
    features = read_cache(cache_path, signature, "features", shape)
    if features is not None and np.isfinite(features).all():
        print(f"Loaded {cache_path.name}", flush=True)
        return features

    started = perf_counter()
    features = compute_features(source, data)
    write_cache(cache_path, signature, features=features)
    print(f"Features: {perf_counter() - started:.1f} s", flush=True)
    return features


def ndcg(groups, scores):
    values = []
    for group in groups:
        labels = np.asarray(group.labels)
        order = np.argsort(-scores[group.rows], kind="stable")[:10]
        discounts = np.log2(np.arange(2, 2 + len(order)))
        gain = (2.0 ** labels - 1)
        ideal = np.sum(np.sort(gain)[::-1][:10] / discounts)
        values.append(float(np.sum(gain[order] / discounts) / ideal) if ideal else 0.0)
    return float(np.mean(values))


def group_rows(groups):
    return np.concatenate([np.arange(group.rows.start, group.rows.stop) for group in groups])


def make_pool(features, groups, columns):
    from catboost import Pool

    rows = group_rows(groups)
    labels = np.concatenate([group.labels for group in groups])
    group_ids = np.repeat([g.query_id for g in groups], [len(g.document_ids) for g in groups])
    return Pool(features[np.ix_(rows, columns)], label=labels, group_id=group_ids)


def write_submission(path, data, scores):
    predictions = {
        object_id: float(score)
        for group in data.groups if group.object_ids is not None
        for object_id, score in zip(group.object_ids, scores[group.rows], strict=True)
    }
    objects_count = sum(len(group.object_ids) for group in data.groups if group.object_ids is not None)
    if len(predictions) != objects_count or len(data.sample_ids) != len(predictions) \
            or len(set(data.sample_ids)) != len(data.sample_ids) or predictions.keys() != set(data.sample_ids) \
            or not np.isfinite(list(predictions.values())).all():
        raise ValueError("Invalid submission IDs or scores.")
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ObjectId", "Score"])
        writer.writerows((object_id, predictions[object_id]) for object_id in data.sample_ids)
    temp.replace(path)
    print(f"{path.name}: {len(predictions):,} rows", flush=True)


def passage_for_query(title, body_words, query):
    wanted = set(tokenize(query))
    start = max(
        range(0, max(len(body_words) - 70, 0) + 1, 45),
        key=lambda offset: len(wanted.intersection(tokenize(" ".join(body_words[offset:offset + 70])))),
    )
    prefix = " ".join(body_words[:32]) + "\n" if start else ""
    return title[:320] + "\n" + prefix + " ".join(body_words[start:start + 70])


def neural_pair_scores(torch, tokenizer, model, queries, passages, encoder, batch_size):
    def embed(texts):
        inputs = tokenizer(
            texts, padding=True, truncation=True, max_length=192, return_tensors="pt"
        ).to("cuda")
        hidden = model(**inputs).last_hidden_state.float()
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return torch.nn.functional.normalize(pooled, p=2, dim=1)

    scores = np.empty(len(queries), dtype=np.float32)
    started = perf_counter()
    with torch.inference_mode():
        if encoder == "e5":
            unique_queries = list(dict.fromkeys(queries))
            query_index = {query: i for i, query in enumerate(unique_queries)}
            query_vectors = torch.cat([
                embed(["query: " + query for query in unique_queries[i:i + batch_size]])
                for i in range(0, len(unique_queries), batch_size)
            ])
        for start in range(0, len(queries), batch_size):
            stop = min(start + batch_size, len(queries))
            if encoder == "e5":
                passage_vectors = embed(["passage: " + passage for passage in passages[start:stop]])
                batch_ids = [query_index[query] for query in queries[start:stop]]
                batch_scores = (query_vectors[batch_ids] * passage_vectors).sum(dim=1)
            else:
                inputs = tokenizer(
                    queries[start:stop], passages[start:stop],
                    padding=True, truncation=True, max_length=192, return_tensors="pt",
                ).to("cuda")
                batch_scores = model(**inputs).logits.flatten()
            scores[start:stop] = batch_scores.float().cpu().numpy()
            if stop == len(scores) or stop // 1024 > start // 1024:
                speed = stop / max(perf_counter() - started, 1e-9)
                print(f"{stop:,} / {len(scores):,} pairs | {speed:.0f} pairs/s", flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite neural scores.")
    return scores


def split_queries(data):
    validation = [g for g in data.groups if g.query_id in data.validation_ids]
    train = [g for g in data.groups if g.labels is not None and g.query_id not in data.validation_ids]
    test = [g for g in data.groups if g.object_ids is not None]
    order = np.random.default_rng(SEED + 1).permutation(len(validation))
    holdout_indexes = set(order[:len(validation) // 4])
    tuning = [g for i, g in enumerate(validation) if i not in holdout_indexes]
    holdout = [g for i, g in enumerate(validation) if i in holdout_indexes]
    return train, validation, tuning, holdout, test


def load_encoder(encoder):
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to compute uncached E5 or BGE scores.")
    name, revision, _ = ENCODERS[encoder]
    model_class = AutoModel if encoder == "e5" else AutoModelForSequenceClassification
    print(f"Loading {name}@{revision[:8]} on {torch.cuda.get_device_name(0)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = model_class.from_pretrained(
        name, revision=revision, torch_dtype=torch.float16, use_safetensors=True,
    ).to("cuda").eval()
    return torch, tokenizer, model


def prepare_neural_pairs(source, missing):
    jobs = defaultdict(list)
    queries, passages = [], [None] * len(missing)
    for position, (group, row) in enumerate(missing):
        document_id = group.document_ids[row - group.rows.start]
        jobs[document_id.encode("ascii")].append(position)
        queries.append(group.text)

    with open_input(source, DOCS_NAME, binary=True) as file:
        for line in file:
            delimiter = line.find(b"\t")
            indexes = jobs.pop(line[:delimiter], None) if delimiter >= 0 else None
            if indexes is None:
                continue
            _, _, title, body = line.rstrip(b"\r\n").split(b"\t", 3)
            title_text = title.decode("utf-8")
            body_words = body.decode("utf-8").split(maxsplit=6000)[:6000]
            for i in indexes:
                passages[i] = passage_for_query(title_text, body_words, queries[i])
            if not jobs:
                break
    if jobs:
        raise ValueError(f"{len(jobs):,} documents missing from the corpus.")
    return queries, passages


def fill_neural_scores(source, groups, encoder, scores, cache_path, signature, top_scores=None):
    missing = []
    reused = 0
    for group in groups:
        rows = np.arange(group.rows.start, group.rows.stop)
        if top_scores is not None:
            rows = rows[np.argsort(-top_scores[group.rows], kind="stable")[:20]]
        ready = np.isfinite(scores[rows])
        reused += int(ready.sum())
        missing.extend((group, int(row)) for row in rows[~ready])
    print(f"{encoder.upper()} | cached {reused:,} | to score {len(missing):,} pairs", flush=True)
    if not missing:
        return

    torch, tokenizer, model = load_encoder(encoder)
    queries, passages = prepare_neural_pairs(source, missing)
    rows = np.fromiter((row for _, row in missing), dtype=np.intp, count=len(missing))
    batch_size = ENCODERS[encoder][2]
    checkpoint = 16_384
    for start in range(0, len(rows), checkpoint):
        stop = min(start + checkpoint, len(rows))
        scores[rows[start:stop]] = neural_pair_scores(
            torch, tokenizer, model, queries[start:stop], passages[start:stop],
            encoder, batch_size,
        )
        write_cache(cache_path, signature, scores=scores)


def final_feature_matrix(source, data, lexical, cache_dir, train, validation, test):
    matrix = np.empty((len(lexical), len(FEATURES) + 3 * len(ENCODERS)), dtype=np.float32)
    matrix[:, :len(FEATURES)] = lexical
    fingerprint = input_fingerprint(source)
    for i, encoder in enumerate(ENCODERS):
        cache_path = cache_dir / f"neural_scores_{encoder}.npz"
        signature = neural_cache_signature(fingerprint, data.validation_ids, encoder)
        scores = read_cache(cache_path, signature, "scores", (len(lexical),))
        if scores is None:
            scores = np.full(len(lexical), np.nan, dtype=np.float32)

        if encoder == "bge" and any(not np.isfinite(scores[group.rows]).all() for group in validation):
            lexical_ranker = fit_ranker(lexical, train, validation)
            validation_rows = group_rows(validation)
            lexical_scores = np.empty(len(lexical), dtype=np.float64)
            lexical_scores[validation_rows] = lexical_ranker.predict(lexical[validation_rows])
            fill_neural_scores(
                source, validation, encoder, scores, cache_path, signature,
                top_scores=lexical_scores,
            )
        for groups in (validation, train, test):
            fill_neural_scores(source, groups, encoder, scores, cache_path, signature)

        first = len(FEATURES) + 3 * i
        for group in data.groups:
            values = scores[group.rows]
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete {encoder} scores for query {group.query_id}.")
            matrix[group.rows, first:first + 3] = np.column_stack(
                (values, minmax(values), relative_rank(values))
            )
    return matrix


def fit_ranker(matrix, train, validation):
    from catboost import CatBoostRanker

    columns = list(range(matrix.shape[1]))
    ranker = CatBoostRanker(
        loss_function="YetiRank", eval_metric="NDCG:top=10;type=Exp;denominator=LogPosition",
        depth=7, learning_rate=0.07, iterations=800, random_seed=SEED,
        thread_count=min(8, os.cpu_count() or 1), allow_writing_files=False,
    )
    ranker.fit(
        make_pool(matrix, train, columns),
        eval_set=make_pool(matrix, validation, columns),
        early_stopping_rounds=80, use_best_model=True, verbose=100,
    )
    return ranker


def run_final(source, data, lexical, cache_dir, submission_path):
    train, validation, tuning, holdout, test = split_queries(data)
    matrix = final_feature_matrix(source, data, lexical, cache_dir, train, validation, test)
    ranker = fit_ranker(matrix, train, tuning)
    prediction = np.empty(len(lexical), dtype=np.float64)
    for name, groups in (("tuning", tuning), ("holdout", holdout), ("test", test)):
        rows = np.concatenate([np.arange(g.rows.start, g.rows.stop) for g in groups])
        prediction[rows] = ranker.predict(matrix[rows])
        if name != "test":
            print(f"{name} nDCG@10: {ndcg(groups, prediction):.6f}", flush=True)
    print(f"validation nDCG@10: {ndcg(validation, prediction):.6f}", flush=True)
    write_submission(submission_path, data, prediction)


def main():
    parser = argparse.ArgumentParser(description="Reproduce the VK MARCO CatBoost + E5 + BGE submission")
    parser.add_argument("data", type=Path, help="Competition ZIP or folder containing its six files")
    parser.add_argument("--submission_file", "--submission-file", type=Path, default=Path("submission.csv"))
    parser.add_argument(
        "--cache-dir", "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / ".solution-cache",
        help="Directory for generated feature and score caches",
    )
    args = parser.parse_args()
    args.cache_dir.mkdir(exist_ok=True, parents=True)
    args.submission_file.parent.mkdir(exist_ok=True, parents=True)
    split = Path(__file__).with_name("validation_queries.csv")
    data = load_data(args.data, split)
    lexical = load_features(args.data, data, args.cache_dir / "lexical_features.npz")
    run_final(args.data, data, lexical, args.cache_dir, args.submission_file)


if __name__ == "__main__":
    main()
