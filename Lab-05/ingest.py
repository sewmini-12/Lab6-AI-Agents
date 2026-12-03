from pathlib import Path
from rag_pipeline import RAG

if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    rag = RAG(sorted((root / 'documents').glob('*.pdf')), root / 'chroma')
    print(f'Indexed {len(rag.chunks)} chunks.')
