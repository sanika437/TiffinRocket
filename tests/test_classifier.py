from reviews import classify, weekly_report


def row(day, theme, sentiment, text):
    return {"date": f"2026-10-{day:02d}", "text": text, "theme": theme, "sentiment": sentiment}


def test_sarcasm_counts_as_what_the_customer_means():
    got = classify(["great, only 90 minutes late 👏"])[0]
    assert got == {"theme": "late_delivery", "sentiment": "negative"}


def test_hinglish_and_typos():
    assert classify(["khana bilkul thanda tha"])[0]["theme"] == "cold_food"
    assert classify(["the food was cuold"])[0]["theme"] == "cold_food"


def test_praise_is_other_and_positive():
    assert classify(["loved the dosa 😋"])[0] == {"theme": "other", "sentiment": "positive"}


def test_weekly_report_tie_goes_alphabetical():
    reviews = [row(5, "price", "negative", "p"), row(5, "cold_food", "negative", "c")]
    assert [x["theme"] for x in weekly_report(reviews, "2026-10-05")] == ["cold_food", "price"]


def test_weekly_report_week_boundaries_are_inclusive():
    reviews = [row(5, "price", "negative", "first day"), row(11, "price", "negative", "last day"),
               row(12, "price", "negative", "next week")]
    assert weekly_report(reviews, "2026-10-05")[0]["count"] == 2


def test_weekly_report_never_returns_more_than_three_or_empty_week():
    themes = ["price", "cold_food", "late_delivery", "wrong_item"]
    reviews = [row(6, t, "negative", t) for t in themes]
    assert len(weekly_report(reviews, "2026-10-05")) == 3
    assert weekly_report([], "2026-10-05") == []


def test_weekly_report_classifies_unlabelled_reviews():
    reviews = [{"date": "2026-10-06", "text": "rider shouted at me"}]
    assert weekly_report(reviews, "2026-10-05")[0]["theme"] == "rude_staff"


def test_example_is_earliest_by_date_then_position():
    reviews = [row(7, "price", "negative", "later"), row(6, "price", "negative", "earlier-a"),
               row(6, "price", "negative", "earlier-b")]
    assert weekly_report(reviews, "2026-10-05")[0]["example"] == "earlier-a"


def test_api_endpoints():
    from app import app
    c = app.test_client()
    week = c.get("/api/weeks").json[0]
    report = c.get(f"/api/report?week={week}").json
    assert 1 <= len(report["top_problems"]) <= 3
    assert c.post("/api/classify", json={"texts": ["food was cold"]}).json[0]["theme"] == "cold_food"
    assert c.post("/api/classify", json={"texts": []}).status_code == 400
    assert c.get("/api/report?week=nonsense").status_code == 400
    assert c.get("/").status_code == 200


def test_trend_has_one_entry_per_week_and_counts_add_up():
    from app import app
    c = app.test_client()
    trend = c.get("/api/trend").json
    assert len(trend) == len(c.get("/api/weeks").json)
    for week in trend:
        assert week["negative"] + week["neutral"] + week["positive"] == week["total"]
        assert 0 <= week["negative_rate"] <= 100


def test_export_is_a_csv_of_the_top_problems():
    from app import app
    c = app.test_client()
    week = c.get("/api/weeks").json[-1]
    res = c.get(f"/api/export?week={week}")
    assert res.status_code == 200 and res.mimetype == "text/csv"
    assert "attachment" in res.headers["Content-Disposition"]
    lines = res.get_data(as_text=True).strip().splitlines()
    assert lines[0].startswith("week_start,rank,theme") and 2 <= len(lines) <= 4
    assert c.get("/api/export?week=nonsense").status_code == 400


def test_reviews_endpoint_filters_and_rejects_bad_week():
    from app import app
    c = app.test_client()
    week = c.get("/api/weeks").json[0]
    got = c.get(f"/api/reviews?week={week}&sentiment=negative&theme=cold_food").json
    assert all(r["sentiment"] == "negative" and r["theme"] == "cold_food" for r in got["reviews"])
    assert c.get("/api/reviews?week=nonsense").status_code == 400
