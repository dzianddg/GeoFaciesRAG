import gc
import os
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def detect_doc_type(filename: str) -> str:
    fname = filename.lower()
    for keywords, tag in config.DOC_TYPE_RULES:
        if any(kw in fname for kw in keywords):
            return tag
    return config.DEFAULT_DOC_TYPE


def load_and_chunk_pdf(pdf_path: Path, splitter) -> list:
    try:
        loader = PyPDFLoader(str(pdf_path))
        pages  = loader.load()
        if not pages:
            log.warning(f"  No text extracted: {pdf_path.name}")
            return []

        chunks   = splitter.split_documents(pages)
        doc_type = detect_doc_type(pdf_path.name)

        for chunk in chunks:
            chunk.metadata["filename"] = pdf_path.name
            chunk.metadata["doc_type"] = doc_type
            chunk.metadata["source"]   = str(pdf_path)

        log.info(f"  ✓ {pdf_path.name}: {len(pages)} pages → {len(chunks)} chunks [{doc_type}]")
        return chunks

    except Exception as e:
        log.error(f"  ✗ Failed: {pdf_path.name} — {e}")
        return []


def get_already_indexed(db_path: Path, embeddings) -> set:
    if not db_path.exists():
        return set()
    try:
        vs  = Chroma(
            persist_directory=str(db_path),
            embedding_function=embeddings,
            collection_name=config.COLLECTION_NAME,
        )
        meta = vs.get()["metadatas"]
        return {m["source"] for m in meta if m and "source" in m}
    except Exception as e:
        log.warning(f"Could not read existing DB: {e}")
        return set()


def index_all_pdfs() -> Chroma:
    pdf_paths  = sorted(config.PDF_FOLDER.glob("**/*.pdf"))
    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY,
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )

    already = get_already_indexed(config.DB_PATH, embeddings)
    new_pdfs = [p for p in pdf_paths if str(p) not in already]

    if not new_pdfs:
        log.info("All PDFs already indexed.")
        return Chroma(
            persist_directory=str(config.DB_PATH),
            embedding_function=embeddings,
            collection_name=config.COLLECTION_NAME,
        )

    log.info(f"Found {len(new_pdfs)} new PDF(s) to index.")
    vectorstore  = None
    total_chunks = 0
    batch_size   = config.INDEXING_BATCH_SIZE

    if config.DB_PATH.exists() and already:
        vectorstore = Chroma(
            persist_directory=str(config.DB_PATH),
            embedding_function=embeddings,
            collection_name=config.COLLECTION_NAME,
        )

    n_batches = (len(new_pdfs) + batch_size - 1) // batch_size

    for i in range(n_batches):
        batch = new_pdfs[i * batch_size : (i + 1) * batch_size]
        log.info(f"Batch {i+1}/{n_batches}: {[p.name for p in batch]}")

        batch_chunks = []
        for pdf_path in batch:
            chunks = load_and_chunk_pdf(pdf_path, splitter)
            batch_chunks.extend(chunks)
            del chunks

        if not batch_chunks:
            continue

        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch_chunks,
                embedding=embeddings,
                persist_directory=str(config.DB_PATH),
                collection_name=config.COLLECTION_NAME,
            )
        else:
            vectorstore.add_documents(batch_chunks)

        total_chunks += len(batch_chunks)
        del batch_chunks
        gc.collect()
        log.info(f"  Batch {i+1} saved. RAM cleared.")

    log.info(f"Done. {total_chunks} chunks added. Run: streamlit run app.py")
    return vectorstore


if __name__ == "__main__":
    index_all_pdfs()