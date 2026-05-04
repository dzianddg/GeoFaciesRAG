import logging
import re
import uuid
import streamlit as st

import config
import retriever as rag
import agent as geo_agent
from retriever import clear_session_history


def _extract_page_refs(text: str) -> tuple[str, list[dict]]:
    """Pull [SHOW_PAGE: filename, page] tags out of the answer text."""
    pattern = r'\[SHOW_PAGE:\s*([^,\]]+),\s*(\d+)\]'
    refs = [
        {"filename": m.group(1).strip(), "page": int(m.group(2).strip())}
        for m in re.finditer(pattern, text)
    ]
    clean = re.sub(pattern, "", text).strip()
    return clean, refs


@st.cache_data(show_spinner=False)
def _render_pdf_page(filename: str, page_num: int) -> bytes | None:
    """Render one PDF page to PNG bytes using PyMuPDF. Result is cached."""
    try:
        import fitz
        for pdf_path in config.PDF_FOLDER.rglob("*.pdf"):
            if pdf_path.name == filename:
                doc  = fitz.open(str(pdf_path))
                idx  = min(page_num, len(doc) - 1)
                page = doc[idx]
                pix  = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8))
                return pix.tobytes("png")
    except Exception as e:
        logging.warning(f"Page render failed ({filename} p{page_num}): {e}")
    return None


def _show_page_images(page_refs: list[dict]) -> None:
    """Display rendered PDF pages for a list of page references."""
    for ref in page_refs:
        img = _render_pdf_page(ref["filename"], ref["page"])
        if img:
            st.image(img,
                     caption=f"{ref['filename']}  —  p.{ref['page']}",
                     use_container_width=True)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Base ── */
.stApp{background:#0e1117;color:#e8e4dc}
[data-testid="stSidebar"]{background:#161b24;border-right:1px solid #2a3040}

/* ── Typography ── */
h1{font-weight:700;font-size:1.8rem!important;color:#e8e4dc!important}
h2,h3{color:#c8d8e8!important}
p,li,label,div{color:#e8e4dc}
.stMarkdown p{color:#e8e4dc}

/* ── Sidebar text ── */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] .stMarkdown{color:#c8d8e8!important}
[data-testid="stSidebar"] .stCaption{color:#7090a0!important}

/* ── Chat messages ── */
[data-testid="stChatMessage"]{background:#161b24;border:1px solid #2a3040;border-radius:10px;margin-bottom:10px}
[data-testid="stChatMessage"] p{color:#e8e4dc!important}

/* ── Chat input ── */
[data-testid="stChatInput"]{background:#161b24!important;border:1px solid #2e4060!important;border-radius:10px!important}
[data-testid="stChatInput"] textarea{background:#161b24!important;border:none!important;color:#e8e4dc!important;font-size:0.95rem!important}
[data-testid="stChatInput"] textarea::placeholder{color:#5a7080!important}

/* ── Text inputs and text areas ── */
.stTextArea textarea{background:#161b24!important;color:#e8e4dc!important;border:1px solid #2e4060!important;border-radius:8px!important}
.stTextArea label{color:#c8d8e8!important;font-weight:600}
.stTextInput input{background:#161b24!important;color:#e8e4dc!important;border:1px solid #2e4060!important}

/* ── Buttons ── */
.stButton button{background:#1a3040!important;color:#e8e4dc!important;border:1px solid #2e4060!important;border-radius:8px!important}
.stButton button:hover{background:#2e4060!important;border-color:#4a9e8a!important}
[data-testid="stBaseButton-primary"]{background:#1a5040!important;border-color:#4a9e8a!important}
[data-testid="stBaseButton-primary"]:hover{background:#4a9e8a!important}

/* ── File uploader ── */
[data-testid="stFileUploader"]{background:#161b24;border:1px dashed #2e4060;border-radius:8px;padding:8px}
[data-testid="stFileUploader"] label{color:#c8d8e8!important}

/* ── Expander ── */
[data-testid="stExpander"]{background:#161b24;border:1px solid #2a3040;border-radius:8px}
[data-testid="stExpander"] summary{color:#c8d8e8!important}

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab"]{color:#7090a0!important}
[data-testid="stTabs"] [aria-selected="true"]{color:#4a9e8a!important;border-bottom-color:#4a9e8a!important}

/* ── Divider ── */
hr{border-color:#2a3040}

/* ── Citations ── */
.citation-box{background:#1a2234;border:1px solid #2e4060;border-left:3px solid #4a9e8a;border-radius:6px;padding:8px 12px;margin:4px 0;font-size:.82rem;color:#a0b8c8}
.doc-type{display:inline-block;background:#0e2a22;color:#4a9e8a;font-size:.7rem;font-weight:600;padding:1px 7px;border-radius:3px;margin-right:8px;text-transform:uppercase}

/* ── Spinner ── */
[data-testid="stSpinner"] p{color:#7090a0!important}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_chain():
    try:
        return rag.setup()
    except FileNotFoundError:
        return None
    except Exception as e:
        st.error(f"Failed to load chain: {e}")
        return None


@st.cache_resource(show_spinner=False)
def get_vectorstore():
    try:
        return rag.load_vectorstore()
    except Exception:
        return None


# ── Session state init ─────────────────────────────────────────────────
# session_id is unique per browser tab — keeps RAG memory separate
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if len(st.session_state.messages) == 0:
    st.session_state.messages.append({
        "role": "assistant",
        "content": (
            "Welcome to **GeoFaciesRAG** 🌊\n\n"
            "Describe a seismic facies or upload an image for interpretation.\n\n"
            "**Example:** *'I see a mounded chaotic facies at 2.4s TWT "
            "at the base of slope — what is this?'*"
        ),
        "sources": [],
    })


def render_citations(sources: list):
    if not sources:
        return
    with st.expander(f"{len(sources)} source(s) retrieved", expanded=False):
        for c in sources:
            st.markdown(
                f'<div class="citation-box">'
                f'<span class="doc-type">{c["doc_type"]}</span>'
                f'<strong>{c["filename"]}</strong> p.{c["page"]}'
                f'<div style="color:#7090a0;font-style:italic;margin-top:3px;">'
                f'"{c["snippet"]}..."</div></div>',
                unsafe_allow_html=True,
            )


chain = get_chain()

# ── Sidebar ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🌊 GeoFaciesRAG")
    st.markdown("*Your Seismic Facies Interpretation buddy*")
    st.divider()

    if chain is None:
        st.error("Knowledge base not found.\nRun: `python indexer.py`")
    else:
        try:
            count = len(rag.get_vectorstore().get()["ids"])
            st.success(f"✓ {count:,} chunks indexed")
        except Exception:
            st.success("✓ Knowledge base loaded")

    st.divider()
    st.markdown(f"**LLM:** `{config.LLM_MODEL}`")
    st.markdown(f"**Embeddings:** `{config.EMBEDDING_MODEL}`")
    st.markdown(f"**Retrieval:** MMR k={config.RETRIEVAL_K}")
    st.divider()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        # Also clear the LangChain session memory
        clear_session_history(st.session_state.session_id)
        # New session_id so history is truly fresh
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    st.divider()
    st.caption("All interpretations are advisory.\nGeoscientist review required.")


# ── Header ─────────────────────────────────────────────────────────────
st.markdown(f"# {config.APP_ICON} {config.APP_TITLE}")
st.markdown(
    f"<p style='color:#7090a0;margin-top:-8px;'>{config.APP_SUBTITLE}</p>",
    unsafe_allow_html=True,
)
st.divider()

tab_chat, tab_image = st.tabs(["Chat", "Image Analysis"])


# ── Tab 1: Chat ────────────────────────────────────────────────────────
with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _show_page_images(msg.get("page_refs", []))
                if msg.get("sources"):
                    render_citations(msg["sources"])

    user_input = st.chat_input(
        "Ask anything — definition, interpretation, follow-up...",
        disabled=(chain is None),
    )

    if user_input and chain:
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append(
            {"role": "user", "content": user_input, "sources": [], "page_refs": []}
        )

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result    = rag.ask(chain, user_input,
                                    session_id=st.session_state.session_id)
            clean_answer, page_refs = _extract_page_refs(result.answer)
            st.markdown(clean_answer)
            _show_page_images(page_refs)
            citations = result.citations()
            render_citations(citations)

        st.session_state.messages.append({
            "role":      "assistant",
            "content":   clean_answer,
            "sources":   citations,
            "page_refs": page_refs,
        })


# ── Tab 2: Image Analysis ──────────────────────────────────────────────
with tab_image:
    st.markdown("### Seismic Image Interpretation")
    st.markdown(
        "Upload a seismic section or attribute map. "
        "The vision agent describes it, retrieves literature, "
        "then writes a structured interpretation report."
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        uploaded = st.file_uploader(
            "Upload seismic image",
            type=["png", "jpg", "jpeg"],
        )
    with col2:
        user_context = st.text_area(
            "Additional context (optional)",
            placeholder="e.g. Miocene, passive margin, deep water\nBlock X-47, base of slope",
            height=120,
        )

    if uploaded and chain:
        image_bytes = uploaded.read()
        vectorstore = get_vectorstore()

        if st.button("Describe Image", use_container_width=True):
            st.session_state.image_bytes = image_bytes
            st.session_state.image_name  = uploaded.name
            with st.spinner("Vision agent reading image..."):
                vision_agent = geo_agent.VisionAgent()
                st.session_state.vision_desc = vision_agent.describe(
                    image_bytes, user_context
                )
            st.session_state.pop("report", None)  # clear stale report

        if "vision_desc" in st.session_state:
            vd = st.session_state.vision_desc

            q_colors = {"good": "green", "partial": "orange", "poor": "red"}
            st.markdown(
                f"Image quality: :{q_colors.get(vd.image_quality,'gray')}"
                f"[**{vd.image_quality.upper()}**]"
            )

            corrected = st.text_area(
                "Review and correct the description (your edits feed the report)",
                value=vd.facies_attributes,
                height=200,
                key="corrected_desc",
            )

            if st.button("Generate Report", use_container_width=True):
                vd.facies_attributes = corrected
                with st.spinner("Retrieving literature and writing report..."):
                    writer = geo_agent.ReportWriterAgent(vectorstore)
                    st.session_state.report = writer.write(vd, user_context)

        # ── Report — lives in session_state so it survives re-runs ────
        if "report" in st.session_state:
            report    = st.session_state.report
            img_bytes = st.session_state.get("image_bytes", image_bytes)
            img_name  = st.session_state.get("image_name", uploaded.name)

            st.divider()
            st.markdown("## Interpretation Report")
            st.image(img_bytes, use_container_width=True)
            st.divider()
            st.markdown(report.report_text)

            st.divider()
            st.markdown("**Sources retrieved**")
            seen = set()
            for doc in report.sources:
                key = f"{doc.metadata.get('filename')}:p{doc.metadata.get('page')}"
                if key not in seen:
                    seen.add(key)
                    st.markdown(
                        f"- `[{doc.metadata.get('doc_type','?')}]` "
                        f"**{doc.metadata.get('filename','?')}** "
                        f"p.{doc.metadata.get('page','?')}"
                    )

            st.divider()
            import base64 as _b64
            mimetype = "image/png" if img_bytes[:4] == b'\x89PNG' else "image/jpeg"
            b64_img  = _b64.b64encode(img_bytes).decode()
            md_out   = (
                f"![Seismic Image](data:{mimetype};base64,{b64_img})\n\n"
                + report.report_text
            )
            st.download_button(
                label="⬇️ Download Report (.md)",
                data=md_out.encode("utf-8"),
                file_name=f"geofaciesrag_{img_name}.md",
                mime="text/markdown",
                key="dl_md",
            )

    elif uploaded and chain is None:
        st.warning(
            "Knowledge base not built yet.\n\n"
            "1. Add PDFs to pdfs/ folder\n"
            "2. Run: `python indexer.py`\n"
            "3. Reload this page"
        )