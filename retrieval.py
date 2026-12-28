import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

WORDS = re.compile(r'[а-яa-z]+|\d+(?:[.,]\d+)?', re.IGNORECASE)
RUSSIAN = re.compile(r'[а-я]+')


def words(text):
    return WORDS.findall(text.lower().replace('ё', 'е'))


def prefix_tokens(text):
    return [token[:5] if token.isalpha() else token for token in words(text) if len(token) > 1 or token.isnumeric()]


def top_indices(scores, allowed, limit):
    candidates = np.flatnonzero(allowed & np.isfinite(scores))
    if len(candidates) > limit:
        cutoff = np.partition(scores[candidates], -limit)[-limit]
        above = candidates[scores[candidates] > cutoff]
        tied = candidates[scores[candidates] == cutoff]
        candidates = np.concatenate((above, tied[:limit - len(above)]))
    return candidates[np.lexsort((candidates, -scores[candidates]))]


class BM25:
    def __init__(self, texts, tokenize):
        self.vectorizer = CountVectorizer(analyzer=tokenize, dtype=np.float32)
        counts = self.vectorizer.fit_transform(texts).tocsr()
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        df = np.bincount(counts.indices, minlength=counts.shape[1]).astype(np.float32)
        idf = np.log1p((len(texts) - df + 0.5) / (df + 0.5))
        length_penalty = 1.5 * (0.25 + 0.75 * lengths / max(lengths.mean(), 1))
        counts.data *= 2.5 / (counts.data + np.repeat(length_penalty, np.diff(counts.indptr)))
        counts.data *= idf[counts.indices]
        self.matrix = counts.tocsc()

    def scores(self, question):
        vocab = self.vectorizer.vocabulary_
        features = sorted({vocab[token] for token in self.vectorizer.analyzer(question) if token in vocab})
        if not features:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        return np.asarray(self.matrix[:, features].sum(axis=1)).ravel()


def rrf(rankings, weights, limit):
    scores = {}
    for ranking, weight in zip(rankings, weights):
        for rank, position in enumerate(ranking, start=1):
            i = int(position)
            scores[i] = scores.get(i, 0.0) + weight / (30 + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:limit]
