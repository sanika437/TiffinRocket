from __future__ import annotations

import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline, make_union

from reviews import load_reviews

SEED = 42

# ---------------------------------------------------------------- approach 1: keywords and rules
THEME_WORDS = {
    "late_delivery": ["late", "delay", "waited", "waiting", "forever", "slow", "took", "time", "min", "hours", "aaya", "tracking"],
    "cold_food": ["cold", "thanda", "lukewarm", "microwave", "warm", "freezing", "chilled", "soggy"],
    "wrong_item": ["wrong", "missing", "instead", "galat", "someone else", "never ordered", "not in bag", "only 1", "mixup", "kahan"],
    "rude_staff": ["rude", "shouted", "yelled", "hung up", "badtameezi", "attitude", "argued", "threw", "bad language", "impatient"],
    "price": ["expensive", "costly", "pricey", "price", "mehenga", "overpriced", "charge", "fee", "fees", "rs ", "worth", "value", "paisa", "tax", "cheap"],
    "app_issue": ["app", "payment", "coupon", "promo", "otp", "refund", "crash", "logging", "checkout", "error", "update", "discount"],
}
NEG_WORDS = ["late", "cold", "thanda", "rude", "wrong", "missing", "expensive", "costly", "mehenga", "crash", "worst", "bekaar",
             "pathetic", "disappointed", "never", "not working", "forever", "shouted", "hung up", "stale", "bad", "delay",
             "waited", "galat", "pricey", "slow", "kharab", "bakwas", "uninstall", "overpriced", "hidden", "doubled"]
POS_WORDS = ["loved", "love", "amazing", "tasty", "best", "yummy", "great", "badhiya", "mast", "10/10", "perfect", "happy",
             "recommended", "maza", "good", "superb", "polite", "nice"]
NEUTRAL_WORDS = ["ok", "fine", "average", "theek", "chalega", "nothing special", "decent", "not bad", "alright", "bit ", "slightly", "a little"]
SARCASM_CUES = ["wow", "thanks for", "love waiting", "great job", "great, only", "amazing speed", "very polite", "lovely rider",
                "great manners", "love how", "great value", "so cheap", "love paying", "nice update", "great app, only"]


def rules_classify(text: str) -> dict:
    t = text.lower()
    scores = {th: sum(t.count(w) for w in ws) for th, ws in THEME_WORDS.items()}
    # the customer complains about the first problem most: earlier mention wins a tie
    first = {th: min((t.find(w) for w in ws if w in t), default=10**6) for th, ws in THEME_WORDS.items()}
    best = max(scores, key=lambda th: (scores[th], -first[th]))
    theme = best if scores[best] > 0 else "other"
    sarcastic = any(c in t for c in SARCASM_CUES)
    neg = sum(w in t for w in NEG_WORDS)
    pos = sum(w in t for w in POS_WORDS)
    neu = sum(w in t for w in NEUTRAL_WORDS)
    if sarcastic or neg > pos:
        sentiment = "neutral" if (neu and not sarcastic and neg <= 1 and neu >= 1 and "but ok" in t) else "negative"
    elif pos > neg:
        sentiment = "positive"
    else:
        sentiment = "neutral"
    if theme != "other" and sentiment == "positive" and not any(w in t for w in ("worth", "value", "deal", "cheap")):
        theme = "other"
    return {"theme": theme, "sentiment": sentiment}


# ---------------------------------------------------------------- approach 2: trained model
def make_model():
    feats = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),  # copes with typos and Hinglish spellings
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
    )
    return make_pipeline(feats, LogisticRegression(C=10, max_iter=3000))


def naive_bayes_model():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    return make_pipeline(CountVectorizer(ngram_range=(1, 2)), MultinomialNB(alpha=0.5))


def accuracy(pred, truth):
    return sum(p == t for p, t in zip(pred, truth)) / len(truth)


def main():
    rows = load_reviews()
    lab = [r for r in rows if r["theme"]]
    unl = [r for r in rows if not r["theme"]]
    X = [r["text"] for r in lab]
    yt = [r["theme"] for r in lab]
    ys = [r["sentiment"] for r in lab]
    print(f"reviews: {len(rows)} total, {len(lab)} labelled, {len(unl)} unlabelled")
    print("theme labels:", dict(Counter(yt)))
    print("sentiment labels:", dict(Counter(ys)))

    idx = list(range(len(lab)))
    tr, te = train_test_split(idx, test_size=0.25, random_state=SEED, stratify=yt)
    Xtr, Xte = [X[i] for i in tr], [X[i] for i in te]
    print(f"\nsplit: train {len(tr)}, held-out test {len(te)} (stratified by theme, seed {SEED})")

    # --- rules (nothing to learn from, so every labelled review is a fair test; we also show the held-out part)
    t0 = time.perf_counter()
    rp = [rules_classify(x) for x in Xte]
    rules_time = (time.perf_counter() - t0) / len(Xte) * 1000
    r_theme = accuracy([p["theme"] for p in rp], [yt[i] for i in te])
    r_sent = accuracy([p["sentiment"] for p in rp], [ys[i] for i in te])
    print(f"\nRULES        theme {r_theme:.3f}  sentiment {r_sent:.3f}  ({rules_time:.4f} s per 1000 reviews)")

    # --- trained models
    results = {}
    for name, factory in (("LogReg (tf-idf word+char)", make_model), ("Naive Bayes (word counts)", naive_bayes_model)):
        mt, ms = factory(), factory()
        t0 = time.perf_counter()
        mt.fit(Xtr, [yt[i] for i in tr]); ms.fit(Xtr, [ys[i] for i in tr])
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pt, ps = mt.predict(Xte), ms.predict(Xte)
        pred_s = (time.perf_counter() - t0) / len(Xte) * 1000
        a, b = accuracy(pt, [yt[i] for i in te]), accuracy(ps, [ys[i] for i in te])
        results[name] = (a, b, fit_s, pred_s)
        print(f"{name:28s} theme {a:.3f}  sentiment {b:.3f}  (train {fit_s:.2f}s, predict {pred_s:.3f}s per 1000)")

    # --- stability: 5-fold CV over all 600 (all three approaches, same folds)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    nt, ns = [], []
    for a_idx, b_idx in skf.split(X, yt):
        m1, m2 = naive_bayes_model(), naive_bayes_model()
        m1.fit([X[i] for i in a_idx], [yt[i] for i in a_idx]); m2.fit([X[i] for i in a_idx], [ys[i] for i in a_idx])
        nt.append(accuracy(m1.predict([X[i] for i in b_idx]), [yt[i] for i in b_idx]))
        ns.append(accuracy(m2.predict([X[i] for i in b_idx]), [ys[i] for i in b_idx]))
    print(f"\n5-fold CV Naive Bayes: theme {sum(nt)/5:.3f}, sentiment {sum(ns)/5:.3f}")
    rall = [rules_classify(x) for x in X]
    print(f"rules on all {len(X)} labelled (nothing to learn): theme {accuracy([p['theme'] for p in rall], yt):.3f}, "
          f"sentiment {accuracy([p['sentiment'] for p in rall], ys):.3f}")
    ct, cs = [], []
    for a_idx, b_idx in skf.split(X, yt):
        m1, m2 = make_model(), make_model()
        m1.fit([X[i] for i in a_idx], [yt[i] for i in a_idx]); m2.fit([X[i] for i in a_idx], [ys[i] for i in a_idx])
        ct.append(accuracy(m1.predict([X[i] for i in b_idx]), [yt[i] for i in b_idx]))
        cs.append(accuracy(m2.predict([X[i] for i in b_idx]), [ys[i] for i in b_idx]))
    print(f"\n5-fold CV LogReg: theme {sum(ct)/5:.3f} (folds {min(ct):.3f}-{max(ct):.3f}), "
          f"sentiment {sum(cs)/5:.3f} (folds {min(cs):.3f}-{max(cs):.3f})")

    # --- using the unlabelled reviews: self-training with confident predictions only
    mt, ms = make_model(), make_model()
    mt.fit(Xtr, [yt[i] for i in tr]); ms.fit(Xtr, [ys[i] for i in tr])
    Xu = [r["text"] for r in unl]
    conf_t, conf_s = mt.predict_proba(Xu).max(1), ms.predict_proba(Xu).max(1)
    for thr in (0.6, 0.8):
        keep = [i for i in range(len(Xu)) if conf_t[i] >= thr and conf_s[i] >= thr]
        m1, m2 = make_model(), make_model()
        m1.fit(Xtr + [Xu[i] for i in keep], [yt[i] for i in tr] + list(mt.predict([Xu[i] for i in keep])))
        m2.fit(Xtr + [Xu[i] for i in keep], [ys[i] for i in tr] + list(ms.predict([Xu[i] for i in keep])))
        a = accuracy(m1.predict(Xte), [yt[i] for i in te]); b = accuracy(m2.predict(Xte), [ys[i] for i in te])
        print(f"self-training (confidence >= {thr}): added {len(keep)} of {len(Xu)} unlabelled -> theme {a:.3f}, sentiment {b:.3f}")

    # --- suspicious labels: out-of-fold predictions that disagree with a label with high confidence
    from sklearn.model_selection import cross_val_predict
    proba = cross_val_predict(make_model(), X, yt, cv=5, method="predict_proba")
    classes = sorted(set(yt))
    sus = []
    for i, p in enumerate(proba):
        k = int(p.argmax())
        if classes[k] != yt[i] and p[k] > 0.7:
            sus.append((p[k], lab[i]["review_id"], X[i], yt[i], classes[k]))
    sus.sort(reverse=True)
    print(f"\nlabels the model strongly disagrees with: {len(sus)} of {len(X)}")
    for conf, rid, text, given, pred in sus[:10]:
        print(f"  {rid} [{given} -> model says {pred}, {conf:.2f}] {text}")

    # --- where the trained model goes wrong (held-out)
    mt, ms = make_model(), make_model()
    mt.fit(Xtr, [yt[i] for i in tr]); ms.fit(Xtr, [ys[i] for i in tr])
    pt, ps = mt.predict(Xte), ms.predict(Xte)
    print("\nheld-out theme errors:")
    for x, p, i in zip(Xte, pt, te):
        if p != yt[i]:
            print(f"  [{yt[i]} -> {p}] {x}")
    print("\nheld-out sentiment errors (first 15):")
    shown = 0
    for x, p, i in zip(Xte, ps, te):
        if p != ys[i] and shown < 15:
            print(f"  [{ys[i]} -> {p}] {x}"); shown += 1
    print("\nrules theme errors (first 12):")
    shown = 0
    for x, p, i in zip(Xte, rp, te):
        if p["theme"] != yt[i] and shown < 12:
            print(f"  [{yt[i]} -> {p['theme']}] {x}"); shown += 1


if __name__ == "__main__":
    main()
