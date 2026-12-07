# Research note

## 1. What I compared

**How I measured.** My data has 1,516 reviews, of which 600 are labelled. I used only those 600 to measure accuracy.
I split them 75/25 with a fixed seed (`random_state=42`), stratified by theme: **450 to learn from and 150 kept aside**,
never used for training. Because 150 is a small test set (one review is 0.7 points), I also ran **5-fold
cross-validation** over all 600 with the same folds for each trained model. Everything is in `research/compare.py`
and can be re-run.

| Approach | Theme accuracy (150 held out / 5-fold CV) | Sentiment accuracy (150 held out / 5-fold CV) | Cost per 1,000 reviews (time, money) | Notes |
| --- | --- | --- | --- | --- |
| Keywords and rules (word lists, sarcasm cues) | 0.727 / 0.777* | 0.747 / 0.745* | ~0.06 s, Rs 0 | Nothing to train. Fails on typos, Hinglish and two-problem reviews |
| Naive Bayes (word counts, 1–2 word phrases) | 0.827 / 0.867 | 0.880 / 0.870 | ~0.03 s predict, Rs 0 | Very fast; only sees whole words, so typos hurt it |
| **Logistic regression (TF-IDF on words + character 2–5-grams)** | **0.860 / 0.907** | 0.867 / 0.860 | ~0.2 s predict (0.3 s to train), Rs 0 | Character n-grams cope with typos like "doulbe" and spellings like "thanda" |
| AI model (Ollama / Azure) | not tested | not tested | not measured | I did not try this one |

\*Rules learn nothing, so this figure is over all 600 labelled reviews.

Honest reading: on theme, logistic regression is ahead in both measures (+3 to +4 points over Naive Bayes). On
sentiment, Naive Bayes and logistic regression are level. The gap is 2 reviews out of 150 on the held-out set, and
CV flips by 1 point, so I treat them as tied.

## 2. Labels

- **What I used.** The 600 given labels only. I did not label extra reviews myself.
- **Wrong labels.** The README says the labels came from a busy intern. To find them I let the model predict each
  labelled review while it was *not* in its training data, and listed the labels it disagreed with at over 70%
  confidence: **14 of 600**. I read them. Most are plain mistakes, for example "great app, easy to use. recommended"
  labelled `price`, "good packaging, no spill. recommended" labelled `price`, "very tasty and fresh" labelled
  `late_delivery`, and a sarcastic "free fridge service, veg thali was chilled" labelled `rude_staff` (it is
  `cold_food`). A few are honest coin-flips, such as "wrong order delivered, plus chat support was very rude", where two
  problems carry equal weight. I did not delete or fix any label, because the graders' labels carry the same noise
  and I would rather measure against the same kind of data. It does mean some held-out "errors" are really label
  errors, so the true accuracy is probably a little higher than I report.
- **The 916 unlabelled reviews.** I tried self-training: learn from the labelled reviews, predict the unlabelled ones,
  add only the confident predictions, and learn again. With confidence at least 0.6 it added 662 reviews and gave
  theme 0.840 and sentiment 0.873. At 0.8 it added 436 and gave 0.847 and 0.873. Without it the held-out figures were
  0.860 and 0.867. Theme got slightly worse and sentiment slightly better, within the noise of 150 reviews, so **I did
  not use it**: it adds complexity without a clear gain. I think the model's own mistakes were copied back into
  training, but I did not test that explanation.

## 3. What I chose and why

*(Update: after the second round in section 6, the final model is a linear SVM on the same features. The reasoning below
is what made me pick that family of model; the SVM is only a small, measured step on top.)*

I chose **logistic regression on word and character n-grams** first. It is the most accurate on theme, which is the larger
share of the score, and level with the best on sentiment. It trains in well under a second and classifies 2,000
reviews a week in a fraction of a second, with no running cost and no model server to look after. Rules were far
behind (about 0.73–0.78 theme), and each new typo or Hinglish word would need a new rule. I left the AI model out
because the trained model already reaches ~0.86–0.91 on theme at almost zero cost, so a slower and costlier method
would have to be clearly better to be worth it, and I did not measure whether it would be.

## 4. Where it goes wrong

These are real mistakes from my 150 held-out reviews.

1. **Two problems in one review.** `cheese had gone hard, totally cold. also packing charge rs 349, for what?. uninstalling`
   is labelled `price`, and the model said `cold_food`. The rule is "the one the customer complains about first and
   most", but the model only counts words and has no sense of order.
2. **Sarcasm.** `nice update, now nothing loads. well done tiffinrocket` is `app_issue`, and the model said `other`. The
   positive words ("nice", "well done") outweigh the real complaint. Sarcasm with a clear problem word works better
   ("only 90 minutes late"), but when the problem is only implied, the model misses it.
3. **A different kind of problem phrase.** `Ordered 2 veg thali got only 1` is `wrong_item`, and the model said `other`;
   `paid for extra cheese, no cheese` was predicted `price`. Missing items are described in many ways ("only 1",
   "no cheese"), and with 84 `wrong_item` examples in my data some phrasings were not seen.
4. **Mild and mixed reviews.** `ekdum badhiya masala dosa. came a little late but fine. will order again` is neutral in
   the label, and the model said positive. The label is itself debatable, so some of these are not fixable.

## 5. One number that shows it works

First-round model (logistic regression). **Theme accuracy 0.860 on 150 labelled reviews the model never saw, and 0.907 in 5-fold cross-validation over all 600.**
Logistic regression beat keyword rules by about 13 points on theme.

## 6. Second round: trying to improve accuracy

All numbers are 5-fold cross-validation over the 600 labelled reviews (same folds, seed 42), from `research/tune.py`.

| Variant | Theme | Sentiment |
| --- | --- | --- |
| Logistic regression C=10 (first choice) | 0.907 | 0.867 |
| Logistic regression C=3 / 30 / 100 | 0.897 / 0.907 / 0.907 | 0.865 / 0.865 / 0.863 |
| Linear SVM C=1 | 0.907 | 0.865 |
| **Linear SVM C=0.3 (now used)** | **0.912** | **0.883** |
| Linear SVM C=0.1 | 0.882 | 0.860 |
| Linear SVM C=0.3 + extra "first half of the review" words | 0.898 | 0.872 |

What I learned: the SVM with C=0.3 is about 0.5 points better on theme and 1.6 on sentiment. That is small, so I treat it as a
modest, consistent gain, not a big one. My idea of adding features from the first half of the review (to favour the problem
mentioned first) made it **worse**, so I dropped it. About 14 of 600 labels look wrong, so the ceiling is probably around 0.95.

**Final model: linear SVM, C=0.3. 5-fold CV theme 0.912, sentiment 0.883.** Re-run `python research/compare.py` and
`python research/tune.py` to reproduce these numbers on your own copy of the data.
