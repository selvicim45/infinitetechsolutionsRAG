import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# NEW imports (v0.2+)
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

load_dotenv()
assert os.getenv("OPENAI_API_KEY"), "Set OPENAI_API_KEY in environment"

INDEX_DIR = "faiss_index"

# ---- Load the vector store + retriever ----
embeddings = OpenAIEmbeddings()
db = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": 2})

# ---- LLM ----
llm = ChatOpenAI(temperature=0)

# ---- Prompt + chains (v0.2 style) ----
system_prompt = (
    "You are InfiniteTech Assistant. Use ONLY the provided context to answer. "
    "If the answer is not in the context, say you don't know. "
    "Be concise and professional.\n\n"
    "Context:\n{context}"
)
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

# Chain that takes retrieved docs + prompt and produces the final answer
docs_chain = create_stuff_documents_chain(llm, prompt)

# Full RAG chain = retriever -> docs_chain
rag_chain = create_retrieval_chain(retriever, docs_chain)

# ---- FastAPI ----
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://infinitetechsolutions.net",
        "https://www.infinitetechsolutions.net",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatIn(BaseModel):
    message: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat")
def chat(body: ChatIn):
    # v0.2 chain expects dict input; returns dict with 'answer' and 'context'
    out = rag_chain.invoke({"input": body.message})
    return {"answer": out.get("answer", "")}
