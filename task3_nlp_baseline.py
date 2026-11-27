
import re, time, json, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

df = pd.read_csv("data/feedback.csv")                      
def clean(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z\s]", " ", t.lower())).strip()
df["clean"] = df.text.apply(clean)
df["tokens"] = df.clean.str.split()
print(df[["text", "clean"]].head(3).to_string(), "\n")

tr, te = train_test_split(df, test_size=0.2, stratify=df.label, random_state=42)
tr.to_csv("data/train.csv", index=False); te.to_csv("data/test.csv", index=False)  # reused in Task 4


pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
                 ("clf", LogisticRegression(max_iter=1000))])
t0 = time.time(); pipe.fit(tr.clean, tr.label); train_time = time.time() - t0
t0 = time.time(); pred = pipe.predict(te.clean); infer_time = time.time() - t0
acc, f1 = accuracy_score(te.label, pred), f1_score(te.label, pred, average="macro")
print(f"TF-IDF baseline: accuracy {acc:.2f}, macro F1 {f1:.2f}")
print(classification_report(te.label, pred))
labels = sorted(df.label.unique())
print("Confusion matrix (rows=true, cols=pred, order=%s)\n%s" % (labels, confusion_matrix(te.label, pred, labels=labels)))

vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
names = np.array(vec.get_feature_names_out())
print("\nTop 10 words per class:")
for i, c in enumerate(clf.classes_):
    print(f"  {c}: {', '.join(names[np.argsort(clf.coef_[i])[-10:][::-1]])}")

json.dump({"model": "TF-IDF + LogReg", "accuracy": acc, "macro_f1": f1, "train_time_s": train_time,
           "inference_time_ms_per_text": infer_time / len(te) * 1000},
          open("results/tfidf_metrics.json", "w"), indent=2)


try:
    import gensim.downloader as api
    glove = api.load("glove-wiki-gigaword-50")
    for w in ["good", "phone"]:
        print(f"5 nearest to '{w}':", [x for x, _ in glove.most_similar(w, topn=5)])
    print("king - man + woman ->", glove.most_similar(positive=["king", "woman"], negative=["man"], topn=1)[0][0])

    def sent_vec(tokens):
        vs = [glove[t] for t in tokens if t in glove]
        return np.mean(vs, axis=0) if vs else np.zeros(50)
    Xtr = np.vstack(tr.tokens.apply(sent_vec)); Xte = np.vstack(te.tokens.apply(sent_vec))
    p2 = LogisticRegression(max_iter=1000).fit(Xtr, tr.label).predict(Xte)
    print(f"Avg-GloVe + LogReg: accuracy {accuracy_score(te.label, p2):.2f}, macro F1 {f1_score(te.label, p2, average='macro'):.2f}")
    print(f"TF-IDF            : accuracy {acc:.2f}, macro F1 {f1:.2f}")
except ImportError:
    print("Install gensim (pip install gensim) to run the GloVe section")
