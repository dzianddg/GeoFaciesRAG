"""
demo_setup.py — Build a tiny synthetic knowledge base for local testing.
Run this once instead of indexer.py to try the app without real PDFs.
Delete geofaciesrag_db/ and run indexer.py when your real PDFs are ready.
"""

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import config

DEMO_DOCS = [
    Document(
        page_content=(
            "Mass Transport Deposits (MTDs) are submarine landslides and debris flows "
            "that produce chaotic to transparent seismic facies. They are characterised by "
            "chaotic internal reflections, irregular bounding surfaces, and absence of coherent "
            "reflectors internally. The base is typically an erosional surface (basal shear plane). "
            "MTDs are common at the base of slope and toe-of-slope settings. They can act as "
            "barriers or baffles to fluid flow, severely reducing reservoir connectivity. "
            "Net-to-gross is typically very low (<0.2). Distinguish from contourites by lack "
            "of any organised internal bedding. Well calibration: expect high GR, low resistivity, "
            "and plastic deformation in cores."
        ),
        metadata={"filename": "Posamentier_Martinsen_MTDs.pdf", "page": 47, "doc_type": "textbook"},
    ),
    Document(
        page_content=(
            "Deep-water channel complexes display high-amplitude continuous reflectors with "
            "concave-up basal erosional surfaces. Internal geometry is typically sigmoid to "
            "parallel. Channels migrate laterally and stack vertically to form channel-belt "
            "complexes. Amplitude anomalies (DHIs) are common where sand-prone fill is present. "
            "Net-to-gross in channel axes can exceed 0.7; levees and overbank deposits are "
            "significantly lower (0.1–0.3). Porosity in well-sorted turbidite sands: 22–28%. "
            "Analogue fields: Jubilee (Ghana), Buzzard (UK North Sea). "
            "Seismic character: high amplitude, continuous, shingled or parallel-fill internal reflectors."
        ),
        metadata={"filename": "Catuneanu_Principles_Seq_Strat.pdf", "page": 312, "doc_type": "textbook"},
    ),
    Document(
        page_content=(
            "Contourite drifts form under thermohaline bottom currents and display mounded "
            "external geometry with divergent to wavy internal reflectors. They differ from "
            "turbiditic systems by lacking erosional basal surfaces and showing bi-directional "
            "downlap. Sediment is typically fine-grained (silts, muds) with occasional sandy "
            "intervals (contourite sand sheets). Reservoir quality is variable: porosity 18–25%, "
            "permeability 10–200 mD in sandy facies. Key seismic attributes: low frequency, "
            "continuous, moderate amplitude; high coherence anomalies mark current-reworked sands. "
            "Reference: Hernández-Molina et al. (2008), Sedimentary Geology."
        ),
        metadata={"filename": "eage_contourites_2019.pdf", "page": 8, "doc_type": "published_paper"},
    ),
    Document(
        page_content=(
            "Carbonate mounds and reefs produce high-amplitude mounded to irregular seismic "
            "facies with chaotic to transparent internal reflectors. They are bounded above by "
            "a high-amplitude reflection (top seal or flooding surface) and may show velocity "
            "pull-up beneath due to high acoustic impedance. Porosity is highly variable "
            "(5–30%) depending on diagenesis; vuggy and fracture porosity dominate production. "
            "Seismic attributes useful for reef delineation: amplitude, instantaneous frequency "
            "(drops inside the mound), and coherence (disrupted around mound flanks). "
            "Analogues: Tengiz (Kazakhstan), Golden Lane (Mexico)."
        ),
        metadata={"filename": "aapg_carbonate_seismic_2021.pdf", "page": 22, "doc_type": "published_paper"},
    ),
    Document(
        page_content=(
            "Submarine fan lobes are sheet-like bodies at the terminus of turbidite systems. "
            "Seismic character: high amplitude, laterally continuous, tabular to slightly "
            "mounded external geometry with parallel internal reflectors. Amplitude variations "
            "track sand distribution — proximal lobes are brighter than distal muddy fringes. "
            "AVO Class IIb or III anomalies are common where gas-charged. "
            "Porosity: 24–30%; permeability: 100–1000 mD in clean, well-sorted sands. "
            "Net-to-gross: 0.4–0.8 in lobe axis, declining sharply to lobe fringe (<0.2). "
            "Key uncertainty: connectivity between stacked lobes depends on interlobe mudstone continuity."
        ),
        metadata={"filename": "Veeken_Seismic_Stratigraphy.pdf", "page": 178, "doc_type": "textbook"},
    ),
    Document(
        page_content=(
            "Bright spots are high-amplitude anomalies caused by a large negative acoustic "
            "impedance contrast at the top of a gas-charged reservoir. Diagnostic criteria: "
            "(1) amplitude scales with sand thickness (tuning), (2) flat spot at gas-water contact, "
            "(3) AVO Class III response (amplitude increases with offset), (4) phase reversal "
            "relative to hard kick events. Dim spots occur where gas reduces impedance contrast "
            "below that of the surrounding shale — common in high-porosity sands with soft shale cap. "
            "False bright spots: coal seams, volcanic sills, tight carbonates. "
            "Risk: always confirm with AVO — hydrocarbon indicators without AVO support carry high uncertainty."
        ),
        metadata={"filename": "Veeken_Seismic_Stratigraphy.pdf", "page": 241, "doc_type": "textbook"},
    ),
    Document(
        page_content=(
            "AVO (Amplitude Versus Offset) analysis classifies reservoir responses into four classes. "
            "Class I: high-impedance sand, amplitude decreases with offset, risk of dim spot. "
            "Class II: near-zero impedance contrast, polarity reversal with offset — hardest to detect. "
            "Class IIb: similar to II but with AVO crossplot anomaly in the third quadrant. "
            "Class III: low-impedance sand (soft), amplitude increases with offset — classic bright spot. "
            "Class IV: low-impedance sand, amplitude decreases with offset despite being a soft kick. "
            "Intercept-gradient crossplot: gas sands plot in quadrant III (Class II/III) or IV. "
            "Brine sands plot near the background trend. Fluid substitution (Gassmann) is mandatory "
            "before AVO forward modelling."
        ),
        metadata={"filename": "aapg_avo_fundamentals.pdf", "page": 14, "doc_type": "published_paper"},
    ),
    Document(
        page_content=(
            "Incised valley fills are characterised by an erosional base cutting down into "
            "underlying strata, often with onlap of fill onto valley flanks. Internal geometry "
            "varies: fluvial gravels at base, estuarine muds in middle, tidal sands at top "
            "(transgressive fill). Seismic facies: chaotic low-amplitude at base, transitioning "
            "to moderate-amplitude parallel reflectors upward. Width: 1–30 km; depth: 10–100 m. "
            "Key sequence stratigraphic context: incision during sea-level fall (LST), fill during "
            "transgression (TST). Reservoir quality in tidal/estuarine sands: porosity 20–28%, "
            "permeability highly variable due to clay drapes on tidal foresets. "
            "(Catuneanu, 2006, Principles of Sequence Stratigraphy, p. 198)"
        ),
        metadata={"filename": "Catuneanu_Principles_Seq_Strat.pdf", "page": 198, "doc_type": "textbook"},
    ),
]


def build_demo_db():
    print("Building demo knowledge base...")
    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY,
    )
    vs = Chroma.from_documents(
        documents=DEMO_DOCS,
        embedding=embeddings,
        persist_directory=str(config.DB_PATH),
        collection_name=config.COLLECTION_NAME,
    )
    print(f"Done — {len(DEMO_DOCS)} demo chunks indexed into {config.DB_PATH}")
    print("Run:  streamlit run app.py")
    return vs


if __name__ == "__main__":
    build_demo_db()
