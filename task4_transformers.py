
import json, time, numpy as np, pandas as pd, torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer,
                          TrainingArguments, pipeline)
from sklearn.metrics import accuracy_score, f1_score

MODEL = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(MODEL)


for s in ["The delivery was excellent.", "My order arrived damaged and support was rude."]:
    enc = tok(s)
    print("\nSentence      :", s)
    print("Tokens        :", tok.convert_ids_to_tokens(enc["input_ids"]))
    print("Input IDs     :", enc["input_ids"])
    print("Attention mask:", enc["attention_mask"])


sents = ["I love this phone, it works perfectly!", "The service was terrible and slow.",
         "The package arrived on Tuesday."]
sa = pipeline("sentiment-analysis")
print("\nSentiment:", sa(sents))
ner = pipeline("ner", aggregation_strategy="simple")
for s in ["Sundar Pichai works at Google in California.", "Amazon shipped my order from Chennai.",
          "Elon Musk visited Berlin to open a Tesla factory."]:
    print("NER:", [(e["word"], e["entity_group"]) for e in ner(s)])


train_df, test_df = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
labels = sorted(train_df.label.unique()); l2i = {l: i for i, l in enumerate(labels)}
class DS(torch.utils.data.Dataset):
    def __init__(self, df):
        self.enc = tok(df.text.tolist(), truncation=True, padding=True, max_length=64)
        self.y = df.label.map(l2i).tolist()
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        d = {k: torch.tensor(v[i]) for k, v in self.enc.items()}; d["labels"] = torch.tensor(self.y[i]); return d

def metrics(p):
    preds = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, preds), "f1": f1_score(p.label_ids, preds, average="macro")}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i)
args = TrainingArguments(output_dir="checkpoints", num_train_epochs=3, per_device_train_batch_size=16,
                         per_device_eval_batch_size=32, learning_rate=5e-5, weight_decay=0.01,
                         eval_strategy="epoch", save_strategy="no", logging_steps=10, report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=DS(train_df), eval_dataset=DS(test_df),
                  compute_metrics=metrics)
t0 = time.time(); trainer.train(); train_time = time.time() - t0
res = trainer.evaluate()
t0 = time.time(); trainer.predict(DS(test_df)); infer_time = (time.time() - t0) / len(test_df) * 1000
trainer.save_model("models/distilbert-feedback"); tok.save_pretrained("models/distilbert-feedback")


tf = json.load(open("results/tfidf_metrics.json"))
table = pd.DataFrame([
    ["TF-IDF + LogReg", tf["accuracy"], tf["macro_f1"], tf["train_time_s"], tf["inference_time_ms_per_text"]],
    ["DistilBERT fine-tuned", res["eval_accuracy"], res["eval_f1"], train_time, infer_time]],
    columns=["Model", "Accuracy", "Macro F1", "Train time (s)", "Inference (ms/text)"])
print("\n", table.round(4).to_markdown(index=False) if hasattr(table, "to_markdown") else table.round(4))
table.round(4).to_csv("results/comparison_table.csv", index=False)

print("""
BERT vs GPT:
1. BERT is an encoder: it reads the whole sentence bidirectionally, giving rich contextual embeddings.
2. GPT is a decoder: it reads left-to-right and is trained to predict the next token (generation).
3. For classification, understanding the full input matters more than generating text, so BERT-style fits.
4. Encoder models like DistilBERT are small, fast and cheap to serve, with strong accuracy after fine-tuning.
5. I would use DistilBERT (fine-tuned) here; GPT-style only if I needed generated replies or zero-shot flexibility.""")
