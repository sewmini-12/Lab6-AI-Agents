from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever()
llm = OllamaLLM(model="llama3.2:3b")

query = "What subjects are in the CS degree?"
docs = retriever.invoke(query)
context = "\n".join([d.page_content for d in docs])
print(llm.invoke(f"Context: {context}\nQuestion: {query}\nAnswer:"))