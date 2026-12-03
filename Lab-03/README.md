# Lab 3 - Tiny Transformer from scratch

Use Python 3.12 (or a GPU notebook) and install `requirements.txt`.
```powershell
pip install -r requirements.txt
python solution.py --stories 300 --epochs 3 --steps 100
python solution.py --stories 300 --epochs 3 --steps 100 --experiments --out experiments
```

All eleven tasks are covered: TinyStories streaming exploration, character
tokenization, shifted next-token targets, explicit embeddings/causal attention/
feed-forward/residual/layer-normalization blocks, AdamW and cross-entropy,
training, train/validation curves, validation perplexity, prompted generation,
three setting experiments, and saving weights/configuration/vocabulary.
Official train and validation splits are separate. Vocabulary comes only from
training; unseen validation characters map to `<UNK>`.

Default: width 64, two layers, four heads, context 64, batch 16, dropout .1,
learning rate .0003. One reported training epoch is a fixed number of sampled
mini-batches, not a full pass over the corpus. Validation is a fixed window
sample, not the entire validation split. Perplexity is exp(cross-entropy) and
is measured per character; do not compare directly to word-token perplexity.

## Performance mechanisms
Causal masking prevents future-token leakage. Positional embeddings encode
order. Residual connections and pre-layer normalization improve optimization.
AdamW, dropout, gradient clipping and a held-out split reduce instability and
help detect overfitting. More layers/epochs can help but increase computation
and can overfit. Tiny subsets and few steps often generate poor stories.
Actual direction of improvement must be checked in `experiments.json`.

## Reload a checkpoint
```python
import torch
from solution import TinyTransformer, generate
checkpoint = torch.load('outputs/layers2_heads4_epochs3.pt', map_location='cpu', weights_only=True)
model = TinyTransformer(**checkpoint['config'])
model.load_state_dict(checkpoint['state_dict'])
print(generate(model, checkpoint['chars'], 'cpu'))
```
No pretrained Transformer is used. Gradio is optional and omitted.
Training has not been executed during preparation; run to create results.
Dataset: https://huggingface.co/datasets/roneneldan/TinyStories
