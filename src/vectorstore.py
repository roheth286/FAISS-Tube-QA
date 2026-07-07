# pyrefly: ignore [missing-import]
from langchain_huggingface import HuggingFaceEmbeddings
# pyrefly: ignore [missing-import]
from langchain_community.vectorstores import FAISS

def setup_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def create_faiss_index(chunks, embedding_model):
    return FAISS.from_texts(chunks, embedding_model)

def perform_similarity_search(faiss_index, query, k=3):
    results = faiss_index.similarity_search(query, k=k)
    return results

def retrieve(query, faiss_index, k=7):
    relevant_context = faiss_index.similarity_search(query, k=k)
    return relevant_context
