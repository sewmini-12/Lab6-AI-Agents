import ollama
import numpy as np

texts = ["I love programming", "Coding is my passion", "I hate bugs"]
vectors = [ollama.embeddings(model='qwen3-embedding:0.6b', prompt=t)['embedding'] for t in texts]

def cosine_similarity(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

print(f"Similarity 1 & 2: {cosine_similarity(vectors[0], vectors[1]):.4f}")
print(f"Similarity 1 & 3: {cosine_similarity(vectors[0], vectors[2]):.4f}")