import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import streamlit as st
from rag_pipeline import RAG

st.set_page_config(page_title='University PDF Assistant')
st.title('University PDF Assistant')
st.caption('Upload text PDFs. Answers must be checked against the cited pages. Runs locally through Ollama.')
files = st.file_uploader('University documents', type='pdf', accept_multiple_files=True)
enhanced = st.checkbox('Hybrid retrieval + reranking', value=True)
if files:
    signature = hashlib.sha256(b''.join(f.name.encode() + f.getvalue() for f in files)).hexdigest()
    if st.session_state.get('signature') != signature:
        try:
            with st.spinner('Indexing PDFs...'), TemporaryDirectory() as temp:
                paths = []
                for i, file in enumerate(files):
                    path = Path(temp) / f'{i}_{Path(file.name).name}'
                    path.write_bytes(file.getvalue())
                    paths.append(path)
                rag = RAG(paths)
            st.session_state.update(rag=rag, signature=signature, messages=[])
        except Exception as exc:
            st.error(f'Indexing failed. Check Ollama/models and readable PDFs. Details: {exc}')
            st.stop()
    for role, content in st.session_state.get('messages', []):
        with st.chat_message(role):
            st.markdown(content)
    if question := st.chat_input('Ask about the uploaded documents'):
        st.session_state.messages.append(('user', question))
        with st.chat_message('user'):
            st.write(question)
        try:
            with st.spinner('Finding evidence...'):
                docs = st.session_state.rag.retrieve(question, enhanced)
                answer = st.session_state.rag.answer(question, docs)
            with st.chat_message('assistant'):
                st.markdown(answer)
                for i, doc in enumerate(docs, 1):
                    with st.expander(f'[{i}] {doc.metadata["source"]} - page {doc.metadata["page"]}'):
                        st.write(doc.page_content)
            st.session_state.messages.append(('assistant', answer))
        except Exception as exc:
            st.error(f'Answer generation failed: {exc}')
else:
    st.info('Upload one or more PDFs to start. Scanned PDFs require OCR outside this demo.')
