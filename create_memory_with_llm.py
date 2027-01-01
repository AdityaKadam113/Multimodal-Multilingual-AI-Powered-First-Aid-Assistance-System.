
from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# NEW IMPORTS
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

VECTORSTORE_DIR = BASE_DIR / "vectorstore" / "db_faiss"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

load_dotenv()


# ==========================================
# 2. LOAD HUGGING FACE EMBEDDINGS
# ==========================================

embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME
)


# ==========================================
# 3. LOAD FAISS DATABASE
# ==========================================

if not VECTORSTORE_DIR.exists():
    raise FileNotFoundError(
        "FAISS database not found. "
        "Run create_memory_for_llm.py first."
    )

db = FAISS.load_local(
    str(VECTORSTORE_DIR),
    embedding_model,
    allow_dangerous_deserialization=True,
)

print("FAISS database loaded successfully!")


# ==========================================
# 4. CREATE HYBRID RETRIEVER
# ==========================================

# FAISS retriever
faiss_retriever = db.as_retriever(
    search_kwargs={"k": 5}
)

# BM25 retriever
# Uses documents already stored in FAISS
all_documents = list(db.docstore._dict.values())

bm25_retriever = BM25Retriever.from_documents(
    all_documents
)

bm25_retriever.k = 5


# ==========================================
# 5. HYBRID SEARCH
# ==========================================

def hybrid_search(question):

    faiss_docs = faiss_retriever.invoke(question)

    bm25_docs = bm25_retriever.invoke(question)

    # Combine results and remove duplicate documents
    combined_docs = []
    seen = set()

    for doc in faiss_docs + bm25_docs:

        doc_id = (
            doc.metadata.get("source", "")
            + doc.page_content
        )

        if doc_id not in seen:
            seen.add(doc_id)
            combined_docs.append(doc)

    return combined_docs


# ==========================================
# 6. CROSS-ENCODER RERANKING
# ==========================================

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank_documents(question, documents):

    if not documents:
        return []

    pairs = [
        (question, doc.page_content)
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    ranked_docs = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    # Return top 3 relevant documents
    return [
        doc for doc, score in ranked_docs[:3]
    ]


# ==========================================
# 7. LOAD GROQ LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# ==========================================
# 8. CREATE PROMPT
# ==========================================

prompt = ChatPromptTemplate.from_template("""
You are a First Aid Guide AI assistant.

Answer the user's question using the provided first-aid context.

Rules:
- Give clear, simple, step-by-step guidance.
- Do not invent medical information.
- If the context does not contain the answer, say so.
- For life-threatening emergencies, advise contacting
  India's emergency number 112 immediately.
- Do not claim to diagnose a medical condition.

Context:
{context}

User Question:
{question}

Answer:
""")


# ==========================================
# 9. CREATE QUESTION-ANSWER FUNCTION
# ==========================================

def ask_question(question):

    # Step 1: Hybrid Search
    documents = hybrid_search(question)

    if not documents:
        return "No relevant information found in the knowledge base."

    # Step 2: Reranking
    documents = rerank_documents(
        question,
        documents
    )

    # Step 3: Prepare Context
    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Step 4: Generate Answer
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return answer


# ==========================================
# 10. TEST THE CHATBOT
# ==========================================

if __name__ == "__main__":

    question = input("Ask a first-aid question: ")

    answer = ask_question(question)

    print("\nFirst Aid Guide AI:")
    print(answer)
