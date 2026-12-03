# PUSL 3205 - Five lab solutions

Five separate folders contain minimal, readable solutions to the supplied sheets.
Original lab PDFs are not included. Use Python 3.12 for the Python labs and a
separate virtual environment per folder. Follow each folder's README.

| Folder | Contents |
|---|---|
| Lab-01 | UCI sentiment exploration, BOW and TF-IDF classification, metrics |
| Lab-02 | Eight product concepts, interactive HTML mock-ups, presentation guide |
| Lab-03 | TinyStories causal Transformer, experiments, checkpoints |
| Lab-04 | 32 QA pairs, LoRA/QLoRA training, original/tuned held-out comparison |
| Lab-05 | Multiple-PDF chat, baseline and hybrid RAG, evaluation and report |

## Setup example
```powershell
cd Lab-01
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python solution.py
```
Lab 2 only needs a browser. Labs 3-4 download datasets/models; GPU training is
recommended. Lab 5 needs Ollama, two local models and a reranker download.

## Completion and verification status
These are source solutions, not a guarantee of marks or completed experiments.
GPU training and Ollama runs must be executed on a compatible environment.
No fabricated metrics, participant feedback or model outputs are included.
Lab 5 uses Group 1 as the selected advanced RAG option; change if your assigned
group differs. Lab 2 includes all group concepts so you can select your group.
Read code and reproduce outputs before a demonstration or submission. Follow
your institution's rules on permitted AI assistance and acknowledge it as needed.

## GitHub
Upload this folder's contents to a NEW repository, not the SkinSafe project.
Do not upload virtual environments, model weights, personal PDFs or secrets.
The `.gitignore` excludes generated caches and weights. Results suitable for
sharing can be added after reviewing them and checking dataset licenses.
