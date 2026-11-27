"""Builds data/feedback.csv: 450 short customer-feedback texts (3 sentiment classes).
Synthetic (template based, with mixed-signal sentences) because the brief allows 'create'.
Swap in a real dataset (e.g. Amazon/IMDB subset) by replacing the CSV: columns text,label."""
import random, pandas as pd
random.seed(42)
subjects = ["The delivery","The app","Customer support","The product","The packaging","The checkout process",
            "The website","My order","The refund process","The battery","The screen","The service"]
pos = ["was excellent","was fast and smooth","exceeded my expectations","works perfectly","was really helpful",
       "is great value for money","was easy to use","made me very happy","was impressive","is fantastic"]
neg = ["was terrible","was very slow","did not work at all","was a huge disappointment","is completely broken",
       "was rude and unhelpful","is overpriced and poor quality","kept crashing","arrived damaged","is awful"]
neu = ["was okay","was average","is what I expected","was neither good nor bad","is acceptable",
       "was fine I guess","did the job","is about the same as others","was normal","has nothing special"]
open_pos = ["Honestly,","Loved it:","Happy customer here.","","Great experience.","Thanks team!"]
open_neg = ["Very upset.","Never again.","","Disappointed.","Worst experience.","Not happy."]
open_neu = ["","Just a note:","Review:","","Mixed feelings.","Overall,"]
close_pos = ["Will buy again.","Highly recommend.","Five stars.","","Keep it up!"]
close_neg = ["Want a refund.","Do not recommend.","One star.","","Fix this please."]
close_neu = ["Three stars.","","Could be better, could be worse.","No strong opinion."]
rows=[]
def make(label, words, op, cl):
    s = random.choice(subjects)
    t = f"{random.choice(op)} {s} {random.choice(words)}. {random.choice(cl)}".strip()
    # 10% of texts get a contrasting clause so the task isn't trivial
    if random.random() < 0.10:
        other = random.choice([pos,neg,neu]); t += f" But {random.choice(subjects).lower()} {random.choice(other)}."
    return " ".join(t.split()), label
for _ in range(150): rows.append(make("positive",pos,open_pos,close_pos))
for _ in range(150): rows.append(make("negative",neg,open_neg,close_neg))
for _ in range(150): rows.append(make("neutral",neu,open_neu,close_neu))
df = pd.DataFrame(rows, columns=["text","label"]).drop_duplicates().sample(frac=1, random_state=42)
df.to_csv("data/feedback.csv", index=False)
print(len(df), "rows\n", df.label.value_counts())
