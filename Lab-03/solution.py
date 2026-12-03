"""A small, causal character Transformer trained from scratch on TinyStories."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from datasets import load_dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=.1, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width), nn.Dropout(.1))

    def forward(self, x):
        mask = torch.triu(torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool), diagonal=1)
        z = self.norm1(x)
        x = x + self.attn(z, z, z, attn_mask=mask, need_weights=False)[0]
        return x + self.ff(self.norm2(x))

class TinyTransformer(nn.Module):
    def __init__(self, vocab, width=64, heads=4, layers=2, context=64):
        super().__init__()
        self.context = context
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*[Block(width, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab)

    def forward(self, tokens):
        x = self.token(tokens) + self.position(torch.arange(tokens.size(1), device=tokens.device))
        return self.output(self.norm(self.blocks(x)))

def batch(data, context, device):
    starts = torch.randint(0, len(data) - context, (16,))
    x = torch.stack([data[i:i + context] for i in starts]).to(device)
    y = torch.stack([data[i + 1:i + context + 1] for i in starts]).to(device)
    return x, y

@torch.no_grad()
def generate(model, chars, device, prompt='Once upon a time', count=150):
    model.eval()
    lookup = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([[lookup.get(c, 0) for c in prompt]], device=device)
    for _ in range(count):
        logits = model(ids[:, -model.context:])[:, -1, :] / .8
        ids = torch.cat([ids, torch.multinomial(logits.softmax(-1), 1)], dim=1)
    return ''.join(chars[i] for i in ids[0].tolist())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stories', type=int, default=300)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--out', default='outputs')
    parser.add_argument('--experiments', action='store_true')
    args = parser.parse_args()
    if min(args.stories, args.epochs, args.steps, args.layers, args.heads) < 1 or 64 % args.heads:
        parser.error('Positive settings required; heads must divide width 64.')
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_stories = [r['text'] for r in load_dataset('roneneldan/TinyStories', split='train', streaming=True).take(args.stories)]
    val_stories = [r['text'] for r in load_dataset('roneneldan/TinyStories', split='validation', streaming=True).take(50)]
    print('Device:', device, '\nExamples:', train_stories[:2])
    print('Training story lengths:', min(map(len, train_stories)), sum(map(len, train_stories)) / len(train_stories), max(map(len, train_stories)))
    chars = ['<UNK>'] + sorted(set('\n'.join(train_stories)))
    lookup = {c: i for i, c in enumerate(chars)}
    encode = lambda stories: torch.tensor([lookup.get(c, 0) for c in '\n'.join(stories)], dtype=torch.long)
    train, val = encode(train_stories), encode(val_stories)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    settings = [(args.layers, args.heads, args.epochs)]
    if args.experiments:
        settings = [(1, 2, args.epochs), (2, 4, args.epochs), (2, 4, args.epochs + 1)]
    summary = []
    for layers, heads, epochs in settings:
        torch.manual_seed(42)
        config = dict(vocab=len(chars), width=64, heads=heads, layers=layers, context=64)
        model = TinyTransformer(**config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        history = []
        for epoch in range(epochs):
            model.train()
            total = 0
            for _ in range(args.steps):
                x, y = batch(train, 64, device)
                loss = nn.functional.cross_entropy(model(x).reshape(-1, len(chars)), y.reshape(-1))
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item()
            model.eval()
            # Fixed validation windows give the experiments the same evaluation inputs.
            losses = []
            with torch.no_grad():
                for start in range(0, min(len(val) - 64, 64 * 20), 64):
                    x = val[start:start + 64][None].to(device)
                    y = val[start + 1:start + 65].to(device)
                    losses.append(nn.functional.cross_entropy(model(x).reshape(-1, len(chars)), y).item())
            history.append({'epoch': epoch + 1, 'train_loss': total / args.steps, 'validation_loss': sum(losses) / len(losses)})
            print(history[-1])
        tag = f'layers{layers}_heads{heads}_epochs{epochs}'
        story = generate(model, chars, device)
        result = {'config': config, 'epochs': epochs, 'history': history, 'perplexity': math.exp(history[-1]['validation_loss']), 'generated_text': story}
        summary.append(result)
        (out / f'{tag}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        torch.save({'state_dict': model.state_dict(), 'config': config, 'chars': chars}, out / f'{tag}.pt')
        plt.plot([r['train_loss'] for r in history], label='Train')
        plt.plot([r['validation_loss'] for r in history], label='Validation')
        plt.xlabel('Epoch index'); plt.ylabel('Cross-entropy'); plt.legend()
        plt.savefig(out / f'{tag}.png'); plt.close()
        print(story)
    (out / 'experiments.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
