import sys; sys.path.insert(0,'.')
from reviews import load_reviews
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline, make_union
from sklearn.model_selection import StratifiedKFold, cross_val_score
rows=[r for r in load_reviews() if r['theme']]
X=[r['text'] for r in rows]; yt=[r['theme'] for r in rows]; ys=[r['sentiment'] for r in rows]
cv=StratifiedKFold(5,shuffle=True,random_state=42)
def feats(lo=2,hi=5,w=(1,2),an="char_wb"):
    return make_union(TfidfVectorizer(analyzer=an,ngram_range=(lo,hi),sublinear_tf=True),TfidfVectorizer(ngram_range=w,sublinear_tf=True))
def run(name,mk):
    a=cross_val_score(mk(),X,yt,cv=cv).mean(); b=cross_val_score(mk(),X,ys,cv=cv).mean()
    print(f"{name:34s} theme {a:.3f} sent {b:.3f}",flush=True)
run("baseline LR C=10",lambda:make_pipeline(feats(),LogisticRegression(C=10,max_iter=3000)))
for C in (3,30,100): run(f"LR C={C}",lambda:make_pipeline(feats(),LogisticRegression(C=C,max_iter=3000)))
run("SVC C=1",lambda:make_pipeline(feats(),LinearSVC(C=1)))
run("SVC C=0.3",lambda:make_pipeline(feats(),LinearSVC(C=0.3)))
run("char 1-4 + words 1-3 SVC",lambda:make_pipeline(feats(1,4,(1,3)),LinearSVC(C=0.5)))
run("char (not wb) 2-5 SVC",lambda:make_pipeline(make_union(TfidfVectorizer(analyzer='char',ngram_range=(2,5),sublinear_tf=True),TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),LinearSVC(C=0.5)))
run("LR balanced C=30",lambda:make_pipeline(feats(),LogisticRegression(C=30,max_iter=3000,class_weight='balanced')))
run("SVC C=0.3 (chosen)",lambda:make_pipeline(feats(),LinearSVC(C=0.3)))
run("SVC C=0.5",lambda:make_pipeline(feats(),LinearSVC(C=0.5)))
