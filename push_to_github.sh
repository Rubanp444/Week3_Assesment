#!/usr/bin/env bash
# Usage: ./push_to_github.sh https://github.com/<your-username>/week3-dl-nlp.git
set -e
[ -z "$1" ] && { echo "Pass your GitHub repo URL"; exit 1; }
git init -b main
git add .gitignore requirements.txt README.md make_dataset.py data/feedback.csv
git commit -m "chore: project setup, dataset and requirements"
git add task1_nn_fundamentals.py results/task1_loss_curves.png
git commit -m "feat: task 1 NumPy XOR network, activations, autograd check"
git add task2_pytorch_pipeline.py
git commit -m "feat: task 2 PyTorch MLP training pipeline with early stopping"
git add task3_nlp_baseline.py results/tfidf_metrics.json
git commit -m "feat: task 3 TF-IDF baseline and GloVe embeddings"
git add task4_transformers.py api/
git commit -m "feat: task 4 DistilBERT fine-tuning and FastAPI /predict"
git add -A && git commit -m "docs: add results" || true
git remote add origin "$1"
git push -u origin main
