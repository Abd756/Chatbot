import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

load_dotenv() 

# 1. Create a document to load
# Create a file named 'knowledge_base.txt' with some content.
# Example content: "The capital of Australia is Canberra. Sydney is the most populous city..."

# 2. Load the document
loader = TextLoader("knowledge.txt")
docs = loader.load()

# 3. Split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(docs)

# 4. Create embeddings and a vector store
# Note: Google's embedding model is used here.
embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# Create a Chroma vector store and store the chunks and their embeddings
vectorstore = Chroma.from_documents(
    documents=chunks, 
    embedding=embedding_model, 
    persist_directory="./chroma_db"
)

# Persist the database to disk
vectorstore.persist()

print("Knowledge base indexing complete.")