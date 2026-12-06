"""How real does generated text look? A quick, honest check with no GPU.

Train a simple classifier (letter-chunk TF-IDF + logistic regression) to tell real addresses from generated ones. If it
can't (AUC near 0.5), the generated text looks real; if it can (AUC near 1), the model is learning from a different kind
of text than it will meet. Then score any candidate text (for example LLM rewrites) by its mean probability of being
real under that classifier: higher is more realistic.

6 Dec 2026, v3 training text: AUC 0.994 (char 2-4-grams); 10 plain shape features alone reach 0.844. Generated text
overuses "hyd", "nr", "TS"/"TG", dashes and 1-2-3 style door numbers (41% of rows vs 18% real), and has fewer commas
and pincodes (75% vs 96%) than real text.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict


def fit(real_texts, gen_texts, n=20000, seed=0):
    """Returns (vectorizer, classifier, cross-validated AUC)."""
    r = pd.Series(list(real_texts)).dropna()
    g = pd.Series(list(gen_texts)).dropna()
    r = r.sample(min(n, len(r)), random_state=seed)
    g = g.sample(min(n, len(g)), random_state=seed)
    x = pd.concat([r, g]).to_numpy()
    y = np.r_[np.ones(len(r)), np.zeros(len(g))]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, sublinear_tf=True, max_features=200000)
    X = vec.fit_transform(x)
    clf = LogisticRegression(max_iter=2000)
    auc = roc_auc_score(y, cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1])
    return vec, clf.fit(X, y), auc


def score(vec, clf, texts):
    """Mean probability of being real for each text (higher = looks more real)."""
    return clf.predict_proba(vec.transform(pd.Series(list(texts)).fillna("")))[:, 1]
