"""Print the weekly report for every week of the data:  python run_weekly_report.py"""

from datetime import date, timedelta

from reviews import load_reviews, weekly_report

rows = load_reviews()
first = min(date.fromisoformat(r["date"]) for r in rows)
last = max(date.fromisoformat(r["date"]) for r in rows)
reviews = [{"date": r["date"], "text": r["text"]} for r in rows]  # no labels: the model classifies everything

week = first
while week <= last:
    print(f"\nWeek starting {week}")
    for i, p in enumerate(weekly_report(reviews, week.isoformat()), 1):
        print(f"  {i}. {p['theme']:<14} {p['count']:>3} reviews   e.g. \"{p['example']}\"")
    week += timedelta(days=7)
