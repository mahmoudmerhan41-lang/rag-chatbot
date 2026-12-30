"""RAG chatbot: load docs, embed, retrieve, answer with citations."""
import os
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

def build_index(path="docs.txt"):
    docs = TextLoader(path).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)
    return FAISS.from_documents(chunks, OpenAIEmbeddings())

def answer(index, question):
    hits = index.similarity_search(question, k=4)
    context = "\n\n".join(h.page_content for h in hits)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return llm.invoke(f"Answer only from context. Cite sources.\n\nContext:\n{context}\n\nQ: {question}").content

if __name__ == "__main__":
    idx = build_index()
    while q := input("Ask: "):
        print(answer(idx, q))
