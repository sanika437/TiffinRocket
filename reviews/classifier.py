from __future__ import annotations

import csv
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline, make_union

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings: review_id, date, text, theme, sentiment
    (theme and sentiment are "" when the review is not labelled). Done for you."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _make_model():
    """Linear SVM on word pairs + character 2-5-grams (tuned in research/tune.py, see RESEARCH.md section 6).
    Character n-grams cope with typos and Hinglish spellings such as "thanda"."""
    features = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
    )
    return make_pipeline(features, LinearSVC(C=0.3))


@lru_cache(maxsize=1)
def _trained_models():
    """Train once (about a second) on every labelled review in data/reviews.csv, then reuse."""
    if not DATA.exists():
        raise FileNotFoundError(f"{DATA} not found. Run: python data/generate.py --me your.email@example.com")
    labelled = [r for r in load_reviews() if r["theme"] and r["sentiment"]]
    texts = [r["text"] for r in labelled]
    theme_model = _make_model().fit(texts, [r["theme"] for r in labelled])
    sentiment_model = _make_model().fit(texts, [r["sentiment"] for r in labelled])
    return theme_model, sentiment_model


def classify(texts: list[str]) -> list[dict]:
    """One {"theme": str, "sentiment": str} per text, in the same order (an empty list gives []).

    theme is one of THEMES: the main problem the review is about. When a review mentions two problems, it is the
    one the customer complains about first and most. A review with no problem (praise, "it was ok", or a complaint
    that is none of the six, such as the taste) is "other".
    sentiment is one of SENTIMENTS: how the customer feels. Sarcasm counts as what they mean:
    "great, only 90 minutes late" is negative.

    We call it on a few hundred reviews you have never seen, written the same way as yours.
    """
    if not texts:
        return []
    theme_model, sentiment_model = _trained_models()
    texts = [str(t) for t in texts]
    return [{"theme": str(th), "sentiment": str(se)}
            for th, se in zip(theme_model.predict(texts), sentiment_model.predict(texts))]


def _label(reviews: list[dict]) -> list[dict]:
    """Return (theme, sentiment) for each review: keep given labels, classify only the blanks."""
    missing = [i for i, r in enumerate(reviews) if not (r.get("theme") and r.get("sentiment"))]
    guessed = dict(zip(missing, classify([reviews[i]["text"] for i in missing])))
    return [guessed.get(i, {"theme": r.get("theme"), "sentiment": r.get("sentiment")}) for i, r in enumerate(reviews)]


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """The top 3 problems in one week, as [{"theme": str, "count": int, "example": str}, ...].

    reviews: dicts with at least "date" ("YYYY-MM-DD") and "text". If a review already has "theme" and "sentiment"
    (both non-empty), use them as they are; otherwise classify it.
    week_start: "YYYY-MM-DD"; the week is that day and the 6 days after it. Ignore reviews outside the week.

    Count only negative reviews, and never the theme "other". Return the 3 themes with the most such reviews,
    most first (a tie goes in alphabetical order of theme); fewer if fewer themes have any. count is the number of
    those reviews; example is the text of the earliest one (by date, then by its place in the list).
    """
    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)
    in_week = [r for r in reviews if start <= date.fromisoformat(str(r["date"])[:10]) <= end]
    labels = _label(in_week)

    problems = {}  # theme -> list of (date, position, text) for negative reviews
    for position, (review, label) in enumerate(zip(in_week, labels)):
        if label["sentiment"] == "negative" and label["theme"] != "other":
            problems.setdefault(label["theme"], []).append((str(review["date"])[:10], position, review["text"]))

    ranked = sorted(problems.items(), key=lambda item: (-len(item[1]), item[0]))[:3]
    return [{"theme": theme, "count": len(items), "example": min(items)[2]} for theme, items in ranked]
