# 🌊 GeoFaciesRAG

**An AI-powered seismic facies interpretation assistant backed by your own geoscience literature.**

GeoFaciesRAG combines a Retrieval-Augmented Generation (RAG) pipeline with a GPT-4o vision agent to let geoscientists ask natural questions about seismic interpretation — and get cited, literature-grounded answers. Upload a seismic section and receive a structured interpretation report in seconds.

> **Open for collaboration** — see [Contributing](#contributing) below.

---

## Project Flowchart

```mermaid
flowchart TD
    A([Your PDFs\ntextbooks · papers · reports]) -->|python indexer.py| B[(ChromaDB\nVector Database\n1000-char chunks)]

    U([User]) -->|Chat question| C{Retriever Pipeline\nretriever.py}
    U -->|Upload seismic image| D[Vision Agent\nagent.py]

    B -->|Top-5 similarity search| C
    C -->|Retrieved context + history| E[GPT-4o-mini\nChat LLM]
    E -->|Cited answer + page images| U

    D -->|Step 1 — Describe image| F[Image Description\nReflectors · Geometry · Quality]
    F -->|User review & correction| G[Report Writer Agent\nagent.py]
    B -->|Top-6 similarity search| G
    G -->|9-section interpretation report| U

    style A fill:#1a3040,color:#e8e4dc
    style B fill:#0e2a22,color:#4a9e8a
    style U fill:#1a2234,color:#e8e4dc
    style C fill:#1a3040,color:#e8e4dc
    style D fill:#1a3040,color:#e8e4dc
    style E fill:#0e2a22,color:#4a9e8a
    style F fill:#1a2234,color:#e8e4dc
    style G fill:#1a3040,color:#e8e4dc
```

---

## Features

| Feature | Description |
|---------|-------------|
| 📚 **RAG Chat** | Ask any geoscience question — definitions, facies interpretations, AVO, sequence stratigraphy — grounded in your own PDF library |
| 🖼️ **Image Analysis** | Upload a seismic section; the vision agent describes it and writes a structured 9-section interpretation report |
| 📄 **Inline page images** | When a figure from a source paper would help, the AI renders and displays that exact PDF page in the chat |
| 🔁 **Multi-turn conversation** | Full conversation memory per browser session — ask follow-up questions naturally |
| 📎 **Downloadable reports** | Export the image interpretation report as a `.md` file with the seismic image embedded |
| 🔖 **Auto-citation** | Every claim is cited `(Filename, p.PAGE)` and expandable in the UI |

---

## Tech Stack

- **LLM & Vision** — OpenAI `gpt-4o-mini`
- **Embeddings** — OpenAI `text-embedding-3-small`
- **Vector database** — ChromaDB
- **RAG framework** — LangChain (LCEL pipeline)
- **UI** — Streamlit
- **PDF rendering** — PyMuPDF

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/dzianddg/GeoFaciesRAG.git
cd GeoFaciesRAG
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install pymupdf fpdf2
```

### 4. Configure your API key

```bash
cp .env.example .env
# Open .env and add your OpenAI API key:
# OPENAI_API_KEY=sk-...
```

### 5. Run the environment check

```bash
python main.py
```

All checks should pass before proceeding.

---

## Adding Your Knowledge Base

PDFs are **not included** in this repository (copyright + size). Place your files in the `pdfs/` folder using the naming convention below, then run the indexer.

### Folder structure

```
pdfs/
├── papers/          ← prefix with  seg_  eage_  aapg_  sepm_  arxiv
├── textbooks/       ← prefix with  catuneanu  posamentier  mitchum  veeken
├── well_reports/    ← prefix with  well_  completion  mud_log  dst_
└── interp_reports/  ← prefix with  interp_  seismic_report  facies_report
```

The filename prefix controls the **document type tag** shown in citations.

### Recommended open-access starter papers

```bash
mkdir -p pdfs/papers pdfs/textbooks

# F3 Netherlands facies benchmark
curl -L "https://arxiv.org/pdf/1901.07659" \
  -o "pdfs/papers/seg_alaudah2019_facies_benchmark_F3.pdf"

# Unsupervised facies with autoencoders
curl -L "https://arxiv.org/pdf/2008.01995" \
  -o "pdfs/papers/seg_puzyrev2020_unsupervised_facies_autoencoder.pdf"

# Deep domain adaptation for seismic facies
curl -L "https://arxiv.org/pdf/2011.10510" \
  -o "pdfs/papers/seg_nasim2020_facies_deep_domain_adaptation.pdf"

# CNN-based seismic facies classification
curl -L "https://arxiv.org/pdf/1905.05428" \
  -o "pdfs/papers/seg_liu2019_seismic_facies_cnn.pdf"

# Seismic interpretation survey
curl -L "https://arxiv.org/pdf/1903.02859" \
  -o "pdfs/textbooks/alregib2019_seismic_interpretation_survey.pdf"
```

### Build the knowledge base

```bash
python indexer.py
```

### Test without real PDFs (demo mode)

```bash
python demo_setup.py   # creates 8 synthetic geoscience chunks
```

---

## Running the App

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Project Structure

```
GeoFaciesRAG/
├── app.py            ← Streamlit UI (chat + image analysis tabs)
├── agent.py          ← VisionAgent (image description) + ReportWriterAgent
├── retriever.py      ← RAG pipeline, conversation memory, prompts
├── indexer.py        ← PDF ingestion → ChromaDB vector store
├── config.py         ← All settings (models, paths, thresholds)
├── main.py           ← Environment preflight check
├── demo_setup.py     ← Synthetic knowledge base for testing
├── requirements.txt
└── pdfs/             ← Your PDFs go here (gitignored)
    ├── papers/
    ├── textbooks/
    ├── well_reports/
    └── interp_reports/
```

---

## How It Works

**Chat tab**

1. Your question → reformulated into a standalone query if it's a follow-up
2. Query converted to a vector → top-5 most similar chunks retrieved from ChromaDB
3. Retrieved chunks + conversation history stuffed into the geoscience prompt
4. GPT-4o-mini writes a cited answer; if a figure would help, it renders that PDF page inline

**Image Analysis tab**

1. Upload a seismic section (PNG/JPG)
2. Vision agent describes it — reflector geometry, amplitude, bounding surfaces
3. You review and correct the description
4. Report writer retrieves supporting literature and produces a 9-section formal report
5. Download the report as `.md` with the image embedded

---

## Contributing

I am actively looking for collaborators to develop this project further. Areas of interest include:

- Expanding the knowledge base with well-log integration
- Improving facies zone annotation and polygon drawing on seismic images
- Adding support for SEG-Y file ingestion
- Multi-user deployment and authentication
- Evaluation benchmarks against labelled seismic datasets (e.g. F3 Netherlands)

If you are a geoscientist, ML engineer, or geophysicist interested in contributing, feel free to open an issue, submit a pull request, or reach out directly.

**Contact:** dzianddafi0@gmail.com

---

## Disclaimer

All interpretations produced by this tool are **advisory only**. Outputs must be reviewed by a qualified geoscientist before use in any technical or commercial decision.

---

## License

MIT License — see `LICENSE` for details.
