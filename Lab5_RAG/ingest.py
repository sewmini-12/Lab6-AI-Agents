from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

with open("data.txt", "w") as f:
    f.write("The university offers Computer Science, Business, and Engineering. The CS degree includes Programming, Networking, and AI.")

loader = TextLoader("data.txt")
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = text_splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings, persist_directory="./chroma_db")
print("Database created successfully!")