# Week 3 Assessment - Deep Learning + NLP (Yoho Technologies)

Customer-feedback sentiment classification: from a NumPy network to a fine-tuned, served DistilBERT.

## Setup
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run order
| Step | Command | Output |
|---|---|---|
| Dataset | `python make_dataset.py` | `data/feedback.csv` (441 texts, 3 classes) |
| Task 1 | `python task1_nn_fundamentals.py` | softmax, XOR preds, autograd, `results/task1_loss_curves.png` |
| Task 2 | `python task2_pytorch_pipeline.py` | param count, best val acc, reload check, LogReg comparison |
| Task 3 | `python task3_nlp_baseline.py` | TF-IDF metrics, top words, GloVe neighbours, analogy |
| Task 4 | `python task4_transformers.py` | tokenizer, pipelines, fine-tune, `results/comparison_table.csv` |
| API | `uvicorn api.main:app --reload` | POST `/predict` at http://127.0.0.1:8000/docs |

## Decisions
- **Task 1:** He-style random init, BCE + sigmoid so output gradient simplifies to `(a - y)/N`. lr=0.01 learns slowly; lr=5 blows the ReLU units out and the net collapses to 0.5 predictions (loss stuck at ln2).
- **Task 2:** scaler fitted on train only (no leakage); BatchNorm + Dropout(0.3); BCEWithLogitsLoss; early stopping (patience 8) restoring the best weights; reload test compares accuracy of original vs new model in eval mode.
- **Task 3:** dataset is synthetic (template-generated, 10% mixed-signal sentences) so scores are very high and optimistic. Replace `data/feedback.csv` (columns `text,label`) with a real dataset for honest numbers.
- **Task 4:** DistilBERT fine-tuned 3 epochs; compared with TF-IDF on accuracy, macro F1, train time, inference time. Empty/whitespace text returns HTTP 422.

## Results
Paste your final numbers/screenshots here after running (comparison table + API screenshot).
