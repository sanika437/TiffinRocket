"""Small Flask backend for the TiffinRocket complaints dashboard."""

import csv
import io
from collections import Counter
from datetime import date, timedelta

from flask import Flask, Response, jsonify, request, send_from_directory

from reviews import THEMES, classify, load_reviews, weekly_report

app = Flask(__name__, static_folder="static", static_url_path="/static")


def _build_rows():
    """Load every review once and fill in missing labels with the model's guess."""
    rows = load_reviews()
    blank = [r for r in rows if not (r["theme"] and r["sentiment"])]
    guesses = classify([r["text"] for r in blank])
    for row, guess in zip(blank, guesses):
        row["theme"], row["sentiment"], row["source"] = guess["theme"], guess["sentiment"], "model"
    for row in rows:
        row.setdefault("source", "labelled")
    return rows


ROWS = _build_rows()


def _week_starts():
    """Every 7-day window from the first review date to the last."""
    days = sorted(date.fromisoformat(r["date"]) for r in ROWS)
    starts, current = [], days[0]
    while current <= days[-1]:
        starts.append(current.isoformat())
        current += timedelta(days=7)
    return starts


def _in_week(week_start):
    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)
    return [r for r in ROWS if start <= date.fromisoformat(r["date"]) <= end]


@app.get("/")
def home():
    return send_from_directory("static", "index.html")


@app.get("/api/weeks")
def weeks():
    return jsonify(_week_starts())


@app.get("/api/report")
def report():
    week = request.args.get("week") or _week_starts()[-1]
    try:
        rows = _in_week(week)
    except ValueError:
        return jsonify(error="week must look like YYYY-MM-DD"), 400
    return jsonify(
        week=week,
        total=len(rows),
        top_problems=weekly_report(rows, week),
        themes=dict(Counter(r["theme"] for r in rows if r["sentiment"] == "negative")),
        sentiments=dict(Counter(r["sentiment"] for r in rows)),
    )


@app.get("/api/trend")
def trend():
    """One entry per week (oldest first) with sentiment counts: feeds the KPI cards, sparklines and line chart."""
    out = []
    for week in _week_starts():
        counts = Counter(r["sentiment"] for r in _in_week(week))
        total = sum(counts.values())
        out.append(dict(
            week=week, total=total, negative=counts["negative"], neutral=counts["neutral"],
            positive=counts["positive"], negative_rate=round(100 * counts["negative"] / total, 1) if total else 0,
        ))
    return jsonify(out)


@app.get("/api/export")
def export():
    """The weekly report as a CSV download (opens in Excel): /api/export?week=YYYY-MM-DD."""
    week = request.args.get("week") or _week_starts()[-1]
    try:
        rows = _in_week(week)
    except ValueError:
        return jsonify(error="week must look like YYYY-MM-DD"), 400
    negatives = sum(1 for r in rows if r["sentiment"] == "negative")
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["week_start", "rank", "theme", "negative_reviews", "share_of_negative_pct", "example"])
    for rank, p in enumerate(weekly_report(rows, week), 1):
        writer.writerow([week, rank, p["theme"], p["count"], round(100 * p["count"] / negatives) if negatives else 0, p["example"]])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=weekly-report-{week}.csv"})


@app.get("/api/reviews")
def reviews():
    try:
        rows = _in_week(request.args["week"]) if request.args.get("week") else ROWS
    except ValueError:
        return jsonify(error="week must look like YYYY-MM-DD"), 400
    for key in ("theme", "sentiment"):
        if request.args.get(key):
            rows = [r for r in rows if r[key] == request.args[key]]
    search = request.args.get("q", "").lower()
    if search:
        rows = [r for r in rows if search in r["text"].lower()]
    return jsonify(total=len(rows), reviews=rows[:200])


@app.post("/api/classify")
def classify_text():
    texts = (request.get_json(silent=True) or {}).get("texts")
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        return jsonify(error='Send JSON like {"texts": ["food was cold"]}'), 400
    return jsonify([{"text": t, **c} for t, c in zip(texts, classify(texts))])


@app.get("/api/themes")
def themes():
    return jsonify(THEMES)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
