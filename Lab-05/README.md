# Lab 5 - Multiple-PDF RAG and Group 1 extension

Python 3.12 is recommended. Install Ollama separately from https://ollama.com.
Run commands from this folder in PowerShell:

```powershell
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import chromadb; print('ChromaDB installed successfully')"
pip freeze > requirements-lock.txt
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
ollama list
```

Ensure Ollama is running; if necessary run `ollama serve` in a second terminal.
Check `http://localhost:11434`. The first reranker run downloads a Hugging Face
model. Internet is needed for installation and initial model downloads.

```powershell
python make_demo.py
python ingest.py
python rag_pipeline.py "What is required to board the shuttle?"
python rag_pipeline.py "What is required to board the shuttle?" --enhanced
streamlit run app.py
```

Upload multiple text PDFs in the browser. Switching the toggle compares dense
retrieval with the enhanced approach. Answers display source filenames, page
numbers and expandable evidence. No paid API key is needed. Do not upload
sensitive documents to a shared deployment. Scanned PDFs require external OCR.

## Group activity: Group 1 - Hybrid Retrieval and Reranking

Selected because no assigned group was given. Groups 2-5 are alternative tasks,
not claimed implementations. See `report.md` for the design and evaluation.

```powershell
python evaluate.py
```

This writes actual baseline/enhanced retrieval results, generated answers and
latencies to `outputs/results.csv` and `outputs/summary.json`. Fill the human
correctness columns using the reference answers; do not invent scores.

## Live demonstration
1. Generate the fictional documents and start Streamlit.
2. Upload library.pdf and transport.pdf together.
3. Ask when the library closes and the shuttle leaves; inspect both sources.
4. Ask an unsupported salary question; inspect whether it abstains.
5. Toggle the enhanced retriever and explain the extra computation.
6. Run evaluation using all eight PDFs and show the generated files.

## Sources
- https://docs.langchain.com/oss/python/integrations/vectorstores/chroma
- https://ollama.com/library/qwen3-embedding
- https://ollama.com/library/llama3.2
- https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2
