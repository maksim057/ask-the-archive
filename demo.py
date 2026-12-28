"""Поиск по вымышленному архиву. В индекс входят только записи, доступные на дату вопроса."""
from datetime import datetime
import numpy as np

from retrieval import BM25, words, prefix_tokens, rrf, top_indices

POSTS = [
    ("2026-03-01", "Занятия по робототехнике начинаются в 17 часов."),
    ("2026-03-04", "Встреча клуба аналитики пройдёт в аудитории 305."),
    ("2026-03-06", "Публикуем расписание лекций по математике."),
    ("2026-03-09", "Встреча клуба аналитики пройдёт в аудитории 412. Это новое место."),
]


def search(question, asked_at, posts=POSTS):
    allowed = [p for p in posts if datetime.fromisoformat(p[0]) <= datetime.fromisoformat(asked_at)]
    if not allowed:
        return []
    rankings = []
    for analyzer in (words, prefix_tokens):
        engine = BM25([text for _, text in allowed], analyzer)
        scores = engine.scores(question)
        rankings.append(top_indices(scores, scores > 0, 10))
    return [allowed[i] for i in rrf(rankings, [1.0, .8], 3)]


if __name__ == "__main__":
    q = "В какой аудитории встреча клуба аналитики?"
    early = search(q, "2026-03-07")
    assert early == search(q, "2026-03-07", POSTS[:-1])
    assert "305" in early[0][1] and all("412" not in p[1] for p in early)
    assert search(q, "2026-02-01") == [] and search("телескоп", "2026-03-07") == []
    assert any("412" in text for _, text in search(q, "2026-03-10"))
    for date, text in early:
        print(date, text)
