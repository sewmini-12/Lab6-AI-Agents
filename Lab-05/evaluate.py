"""Record real retrieval metrics/latency and answers; correctness is human-scored."""
import csv
import json
import statistics
import time
from pathlib import Path
from rag_pipeline import RAG

def main():
    root = Path(__file__).resolve().parent
    questions = json.loads((root / 'evaluation.json').read_text())
    rag = RAG(sorted((root / 'documents').glob('*.pdf')), root / 'chroma')
    # Warm up both paths so downloads/loading are not mixed with steady-state latency.
    for enhanced in (False, True):
        docs = rag.retrieve(questions[0]['question'], enhanced)
        rag.answer(questions[0]['question'], docs)
    rows, summary = [], {}
    for mode, enhanced in [('baseline', False), ('hybrid_reranked', True)]:
        group = []
        for item in questions:
            start = time.perf_counter()
            docs = rag.retrieve(item['question'], enhanced)
            retrieval_seconds = time.perf_counter() - start
            answer = rag.answer(item['question'], docs)
            elapsed = time.perf_counter() - start
            ranked = [d.metadata['source'] for d in docs]
            relevant = set(item['supporting_documents'])
            hits = relevant.intersection(ranked)
            recall = len(hits) / len(relevant) if relevant else None
            rr = next((1 / i for i, source in enumerate(ranked, 1) if source in relevant), 0) if relevant else None
            row = dict(mode=mode, question=item['question'], reference_answer=item['reference_answer'],
                       generated_answer=answer, retrieved_sources=';'.join(ranked), recall_at_5=recall,
                       reciprocal_rank_at_5=rr, retrieval_seconds=retrieval_seconds, total_seconds=elapsed,
                       human_correctness_0_to_1='', human_abstention_correct_0_or_1='')
            rows.append(row); group.append(row)
        summary[mode] = {'document_recall_at_5': statistics.mean(r['recall_at_5'] for r in group if r['recall_at_5'] is not None),
                         'mrr_at_5': statistics.mean(r['reciprocal_rank_at_5'] for r in group if r['reciprocal_rank_at_5'] is not None),
                         'mean_retrieval_seconds': statistics.mean(r['retrieval_seconds'] for r in group),
                         'mean_total_seconds': statistics.mean(r['total_seconds'] for r in group),
                         'answer_correctness': 'Pending human scoring of results.csv; not fabricated.'}
    out = root / 'outputs'; out.mkdir(exist_ok=True)
    with (out / 'results.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
