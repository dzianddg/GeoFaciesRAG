"""
agent.py — Vision Agent + Report Writer (LangChain 0.3+)
=========================================================
RetrievalQA replaced with create_retrieval_chain (LCEL).
"""

import base64
import logging
from dataclasses import dataclass

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

import config

log = logging.getLogger(__name__)


def encode_image(image_bytes: bytes) -> tuple[str, str]:
    b64      = base64.b64encode(image_bytes).decode("utf-8")
    mimetype = "image/png" if image_bytes[:4] == b'\x89PNG' else "image/jpeg"
    return b64, mimetype


@dataclass
class VisionDescription:
    raw_description:   str
    facies_attributes: str
    image_quality:     str


@dataclass
class InterpretationReport:
    report_text:  str
    sources:      list
    vision_desc:  VisionDescription
    user_context: str


VISION_SYSTEM_PROMPT = """You are an expert seismic interpreter describing a seismic
section or attribute map for a colleague who cannot see it.

Your job is ONLY to describe — do NOT interpret yet.

Describe in this exact order:

IMAGE QUALITY
Rate readability: Good / Partial / Poor. Note any issues.

SCALE & ORIENTATION
Visible axes (TWT, depth, distance). Orientation if shown.

REFLECTOR CHARACTER
Continuity, amplitude, frequency.

EXTERNAL GEOMETRY
Overall shape: tabular / wedge / mounded / lenticular / irregular.

INTERNAL CONFIGURATION
parallel / sub-parallel / divergent / sigmoid / chaotic / transparent.

BOUNDING SURFACES
Top and base: conformable / erosional / onlap / downlap / toplap.

NOTABLE FEATURES
Anomalies, bright spots, faults, unconformities, well ties."""

# Report prompt — image is primary; literature is supporting evidence only
REPORT_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     """You are a senior seismic stratigrapher interpreting a SPECIFIC seismic image.
The image description is your PRIMARY source. Retrieved literature is SUPPORTING
EVIDENCE ONLY — cite it where it backs up what you observe in this image.

RULES:
- Sections 1 and 2 must describe what is literally visible in THIS image — not generic facies knowledge.
- Never write a generic description of a facies type. Describe what YOU SEE here.
- Cite literature as (Filename, p.PAGE) only to support observations, not replace them.
- Confidence: HIGH / MEDIUM / LOW — always give a one-line reason.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SEISMIC FACIES INTERPRETATION REPORT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## 1. FACIES UNITS IDENTIFIED
List every distinct unit visible in this image:
| # | Facies Unit Name | Key Seismic Attributes Observed | Position in Image |
|---|-----------------|--------------------------------|-------------------|

## 2. INTERPRETATION (per unit)
For each unit from Section 1:
**Unit #N — [name]**
- **Environment:** [depositional setting]
- **Confidence:** HIGH / MEDIUM / LOW — [one-line reason]
- **Reasoning:** [2 sentences grounded in what you see in the image]

## 3. EVIDENCE BASE
Specific attributes observed in this image supporting the interpretations. Cite literature analogues.

## 4. ALTERNATIVE INTERPRETATIONS
| Alternative | Evidence for | Evidence against |
|-------------|-------------|-----------------|

## 5. STRATIGRAPHIC / SEQUENCE CONTEXT
How do the units relate to each other? Systems tract? Relative age? Stacking pattern?

## 6. RESERVOIR IMPLICATIONS
Per unit: expected porosity range, net-to-gross, lateral continuity, fluid potential. Cite source.

## 7. CALIBRATION OPPORTUNITIES
What well data (GR, sonic, resistivity, core) would confirm or refute each interpretation?

## 8. RECOMMENDATIONS
Prioritised next steps ranked by uncertainty reduction value.

## 9. LIMITATIONS & CAVEATS
Image quality issues, missing scale bar, colour rendering limitations, key assumptions.

Retrieved context:
{context}"""),
    ("human", "{input}"),
])


class VisionAgent:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=config.VISION_MODEL,
            temperature=0,
            max_tokens=config.VISION_MAX_TOKENS,
            openai_api_key=config.OPENAI_API_KEY,
        )

    def describe(self, image_bytes: bytes, user_context: str = "") -> VisionDescription:
        b64, mimetype = encode_image(image_bytes)
        context_note  = f"\n\nAdditional context: {user_context}" if user_context else ""

        # Note: using langchain_core.messages here, not langchain.schema
        # langchain.schema is deprecated in LangChain 0.3
        messages = [
            SystemMessage(content=VISION_SYSTEM_PROMPT),
            HumanMessage(content=[
                {
                    "type": "text",
                    "text": f"Describe this seismic image systematically.{context_note}"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url":    f"data:{mimetype};base64,{b64}",
                        "detail": "high",
                    }
                }
            ])
        ]

        log.info("VisionAgent: sending image to API...")
        response = self.llm.invoke(messages)
        desc     = response.content

        quality = "good"
        if "partial" in desc.lower()[:200]:
            quality = "partial"
        elif "poor" in desc.lower()[:200]:
            quality = "poor"

        attrs = f"{user_context}\n\n{desc}" if user_context else desc

        return VisionDescription(
            raw_description=desc,
            facies_attributes=attrs,
            image_quality=quality,
        )


class ReportWriterAgent:
    def __init__(self, vectorstore):
        llm = ChatOpenAI(
            model=config.LLM_MODEL,
            temperature=0,
            max_tokens=config.REPORT_MAX_TOKENS,
            openai_api_key=config.OPENAI_API_KEY,
        )
        retriever          = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 6},
        )
        doc_chain          = create_stuff_documents_chain(llm, REPORT_PROMPT)
        self.chain         = create_retrieval_chain(retriever, doc_chain)

    def write(self, vision_desc: VisionDescription, user_context: str = "") -> InterpretationReport:
        query = vision_desc.facies_attributes
        if user_context:
            query = f"Geological context: {user_context}\n\n{query}"

        log.info("ReportWriterAgent: generating report...")
        raw = self.chain.invoke({"input": query})

        return InterpretationReport(
            report_text=raw["answer"],
            sources=raw.get("context", []),   # LCEL uses "context"
            vision_desc=vision_desc,
            user_context=user_context,
        )


def analyze_image(
    image_bytes: bytes,
    vectorstore,
    user_context: str = "",
) -> InterpretationReport:
    vision = VisionAgent()
    desc   = vision.describe(image_bytes, user_context)
    writer = ReportWriterAgent(vectorstore)
    return writer.write(desc, user_context)