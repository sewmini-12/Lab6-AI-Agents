from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader
import os

with open("university_handbook.txt", "w") as f:
    f.write("The main subjects in the Computer Science degree are Programming, Networking, Databases, and Artificial Intelligence. The Dean is Dr. Smith. The tuition fee is 5000 USD per year.")


print("Setting up RAG...")
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
loader = TextLoader("university_handbook.txt")

vectorstore = Chroma.from_documents(loader.load(), embeddings)
retriever = vectorstore.as_retriever()

query = "What are the main subjects in the computer science degree?"
print(f"\nUser: {query}")

print("Searching handbook...")
docs = retriever.invoke(query)
context = "\n".join([d.page_content for d in docs])
print(f"[Tool Output]: {context}")


print("\nGenerating answer...")
llm = OllamaLLM(model="llama3.2:3b")
prompt = f"Use the following context to answer the question.\nContext: {context}\nQuestion: {query}\nAnswer:"
response = llm.invoke(prompt)
print("\nAgent:", response)