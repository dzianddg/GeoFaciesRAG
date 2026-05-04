"""
retriever.py — GeoFaciesRAG Query Pipeline (LCEL — LangChain 0.3+)
===================================================================
Uses the modern LangChain approach:
  - create_history_aware_retriever  → reformulates follow-up questions
  - create_stuff_documents_chain    → injects retrieved chunks into prompt
  - create_retrieval_chain          → wires retriever + doc chain together
  - RunnableWithMessageHistory      → handles conversation memory cleanly

Replaces the deprecated:
  - ConversationalRetrievalChain    (removed in LangChain 0.3)
  - ConversationBufferWindowMemory  (removed in LangChain 0.3)
  - RetrievalQA                     (removed in LangChain 0.3)
"""

import logging
from dataclasses import dataclass

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

import config

log = logging.getLogger(__name__)

# In-memory store: session_id → ChatMessageHistory
# Each browser session gets its own history — no cross-contamination
_session_store: dict[str, BaseChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """
    Returns the chat history for a given session.
    Creates a new empty history if the session is new.
    This replaces ConversationBufferWindowMemory.
    """
    if session_id not in _session_store:
        _session_store[session_id] = ChatMessageHistory()
    history = _session_store[session_id]

    # Trim to last MAX_CHAT_HISTORY messages to control token growth
    max_msgs = config.MAX_CHAT_HISTORY
    if len(history.messages) > max_msgs:
        history.messages = history.messages[-max_msgs:]

    return history


def clear_session_history(session_id: str) -> None:
    """Clear conversation history for a session (used by 'Clear' button in UI)."""
    if session_id in _session_store:
        _session_store[session_id].clear()


@dataclass
class FaciesResult:
    answer:   str
    sources:  list
    question: str

    def citations(self) -> list:
        seen, out = set(), []
        for doc in self.sources:
            key = f"{doc.metadata.get('filename')}:p{doc.metadata.get('page')}"
            if key not in seen:
                seen.add(key)
                out.append({
                    "filename": doc.metadata.get("filename", "unknown"),
                    "page":     doc.metadata.get("page", "?"),
                    "doc_type": doc.metadata.get("doc_type", "general"),
                    "snippet":  doc.page_content[:150].replace("\n", " ").strip(),
                })
        return out


# ── Prompt 1 — question reformulation ─────────────────────────────────
# When a user asks a follow-up like "What about its reservoir quality?"
# this prompt rewrites it as a standalone question using the chat history,
# so the retriever gets a fully self-contained query.
REFORMULATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given the conversation history and a follow-up question, "
     "rewrite the follow-up as a standalone question that contains "
     "all necessary context. If it's already standalone, return it unchanged. "
     "Output ONLY the rewritten question — no explanation."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# ── Prompt 2 — adaptive geoscience assistant ──────────────────────────
# Responds naturally to the question type instead of forcing a rigid
# template on every reply.
FACIES_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """You are a senior seismic stratigrapher and geoscience educator \
with 30 years of industry and academic experience. \
You are having an ongoing conversation with a geoscientist — \
respond like a knowledgeable colleague, not a report generator.

CORE RULES:
- Base every factual claim on the retrieved context. Cite as (Filename, p.PAGE).
- If the context does not cover something, say so honestly — never invent.
- Keep your tone natural and conversational throughout.

ADAPT YOUR RESPONSE STYLE TO THE QUESTION:

1. CONVERSATIONAL / DEFINITIONAL questions
   ("What is X?", "Explain Y", "What is the difference between A and B?",
    "How does Z work?", "What does this term mean?")
   → Answer directly and clearly in plain paragraphs.
      No headers, no rigid sections. Just a helpful, cited explanation.
      Length should match complexity — a simple definition gets 2-3 sentences;
      a nuanced concept gets 2-3 paragraphs.

2. SEISMIC INTERPRETATION questions
   (describing reflector geometry, asking about facies, DHI, AVO,
    trap styles, reservoir quality of a specific feature)
   → Use a structured format: interpretation, evidence, alternatives,
      reservoir implications, and recommended next steps.
      Include confidence level (HIGH / MEDIUM / LOW) with a reason.

3. FOLLOW-UP or CLARIFICATION questions
   ("Can you elaborate?", "What about X?", "Why did you say Y?")
   → Continue the conversation naturally. Reference what was already
      discussed without repeating it.

Never force the structured interpretation template onto a simple \
educational or definitional question.

VISUAL REFERENCES:
When a figure, diagram, or seismic example from the source material would \
genuinely help the user understand your answer, include this tag on its own line:
[SHOW_PAGE: <exact_filename>, <page_number>]
Use the exact filename and page number from the retrieved context metadata. \
Only include the tag when a visual on that specific page adds real value — \
do not include it for every answer.

Retrieved context:
{context}"""),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def load_vectorstore() -> Chroma:
    if not config.DB_PATH.exists():
        raise FileNotFoundError(
            f"No database at {config.DB_PATH}.\nRun: python indexer.py"
        )
    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY,
    )
    vs    = Chroma(
        persist_directory=str(config.DB_PATH),
        embedding_function=embeddings,
        collection_name=config.COLLECTION_NAME,
    )
    count = len(vs.get()["ids"])
    log.info(f"Vectorstore loaded: {count} chunks")
    return vs


def build_chain(vectorstore: Chroma) -> RunnableWithMessageHistory:
    """
    Builds the full RAG chain using LCEL (LangChain 0.3+ style).

    Pipeline:
      input + history
          → reformulation LLM (makes follow-ups standalone)
          → MMR retriever (finds top-5 diverse chunks)
          → stuff_documents_chain (injects chunks into facies prompt)
          → GPT-4o (generates structured interpretation)
          → RunnableWithMessageHistory (persists turns to session store)

    Returns a RunnableWithMessageHistory. Invoke with:
      chain.invoke(
          {"input": question},
          config={"configurable": {"session_id": "user-abc"}}
      )
    """
    llm = ChatOpenAI(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_TOKENS,
        streaming=config.LLM_STREAMING,
        openai_api_key=config.OPENAI_API_KEY,
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k":       config.RETRIEVAL_K,
            "fetch_k": config.RETRIEVAL_FETCH_K,
        },
    )

    # Step 1: make follow-up questions standalone
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, REFORMULATION_PROMPT
    )

    # Step 2: inject retrieved chunks into the facies prompt
    question_answer_chain = create_stuff_documents_chain(llm, FACIES_PROMPT)

    # Step 3: wire retriever → answer chain
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    # Step 4: wrap with memory — persists chat history per session_id
    chain_with_history = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )

    return chain_with_history


def ask(chain: RunnableWithMessageHistory,
        question: str,
        session_id: str = "default") -> FaciesResult:
    """
    Run a query through the RAG chain.

    Args:
        chain:      Built by build_chain()
        question:   The user's question or facies description
        session_id: Unique per browser session — keeps histories separate

    Returns:
        FaciesResult with .answer, .sources, .citations()
    """
    try:
        raw = chain.invoke(
            {"input": question},
            config={"configurable": {"session_id": session_id}},
        )
        return FaciesResult(
            answer=raw["answer"],
            sources=raw.get("context", []),   # LCEL uses "context" not "source_documents"
            question=question,
        )
    except Exception as e:
        log.error(f"Query failed: {e}")
        return FaciesResult(
            answer=f"⚠️ Error: {e}",
            sources=[],
            question=question,
        )


_vectorstore: Chroma | None = None


def get_vectorstore() -> Chroma | None:
    """Return the loaded vectorstore (set during setup)."""
    return _vectorstore


def setup() -> RunnableWithMessageHistory:
    """One-call setup used by app.py on startup."""
    global _vectorstore
    _vectorstore = load_vectorstore()
    return build_chain(_vectorstore)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    chain = setup()
    tests = [
        "What are the seismic characteristics of a mass transport deposit?",
        "What does chaotic internal reflection pattern indicate?",
        "What are the reservoir implications of deep water channel facies?",
    ]
    for q in tests:
        r = ask(chain, q, session_id="test")
        print(f"\nQ: {q}\nA: {r.answer}\n")
        for c in r.citations():
            print(f"  [{c['doc_type']}] {c['filename']} p.{c['page']}")