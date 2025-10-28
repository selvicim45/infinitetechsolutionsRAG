from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

PDF_PATH = "data/InfiniteTechSolutions.pdf"
INDEX_DIR = "faiss_index"

def main():
    load_dotenv()
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(pages)

    embeddings = OpenAIEmbeddings()
    db = FAISS.from_documents(docs, embeddings)

    Path(INDEX_DIR).mkdir(exist_ok=True)
    db.save_local(INDEX_DIR)
    print(f"Index built at: {INDEX_DIR}")

if __name__ == "__main__":
    main()
