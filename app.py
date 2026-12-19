import html
import os
import numpy as np
import pandas as pd
import ollama
import streamlit as st
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer, util

N_PIECES = 10
MODEL = "llama3.2"
CONTEXT_CHARS = 350       # characters of each abstract the model reads

GRAPH_QUERY = """
MATCH (p:Paper) WHERE p.id IN $ids
OPTIONAL MATCH (a:Author)-[:WROTE]->(p)
OPTIONAL MATCH (p)-[:IN_TOPIC]->(t:Topic)
OPTIONAL MATCH (p)-[:IN_CATEGORY]->(c:Category)
RETURN p.id AS id, collect(DISTINCT a.name)[..3] AS authors,
       collect(DISTINCT c.code) AS cats, t.name AS topic
"""

SYSTEM = (
    "You are a research assistant. Answer the question using ONLY the "
    "papers provided. Write 3 to 5 simple sentences. Cite papers like [1], [2]. "
    "If the papers do not contain the answer, say you could not find it."
)

EXAMPLE_QUESTIONS = [
    "How do robots learn to manipulate objects?",
    "What methods reduce hallucinations in LLMs?",
    "How do diffusion models generate images?",
    "How does RL improve reasoning in AI?",
]

# Crisp, brighter topic badge palettes (background, border, text)
TOPIC_PALETTES = [
    ("rgba(167, 139, 250, 0.22)", "#A78BFA", "#F3EFFF"),  # violet
    ("rgba(125, 211, 252, 0.18)", "#7DD3FC", "#E0F2FE"),  # sky
    ("rgba(240, 171, 252, 0.18)", "#E879F9", "#FAE8FF"),  # orchid
    ("rgba(252, 211, 77, 0.16)",  "#FCD34D", "#FEF3C7"),  # gold
    ("rgba(129, 140, 248, 0.22)", "#818CF8", "#E0E7FF"),  # periwinkle
]


def _render_html(markup: str) -> None:
    """Strip leading indentation and blank lines so Markdown never turns HTML/SVG into a code block."""
    clean = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def _topic_style(topic_name: str) -> str:
    idx = sum(ord(ch) for ch in topic_name) % len(TOPIC_PALETTES)
    bg, border, fg = TOPIC_PALETTES[idx]
    return f"background:{bg};border-color:{border};color:{fg};"


@st.cache_resource
def load_all():
    embs, ids = [], []
    for i in range(N_PIECES):
        embs.append(np.load(f"embeddings/emb_{i}.npy"))
        with open(f"embeddings/ids_{i}.txt") as f:
            ids += f.read().split("\n")
    emb = np.vstack(embs)

    df = pd.read_json("data/clean_papers.jsonl", lines=True,
                      nrows=len(ids), dtype=False)
    assert df["id"].tolist() == ids, "ids do not match!"

    model = SentenceTransformer("all-MiniLM-L6-v2")
    driver = GraphDatabase.driver(
        "neo4j://localhost:7687",
        auth=("neo4j", os.environ["NEO4J_PASSWORD"]))
    return emb, df, model, driver


def graph_facts(driver, paper_ids):
    with driver.session() as session:
        result = session.run(GRAPH_QUERY, ids=paper_ids)
        return {r["id"]: r for r in result}


def _set_example_question(text: str) -> None:
    st.session_state["question_input"] = text


def _inject_galaxy_css() -> None:
    _render_html(
        """
<style>
:root {
    --bg-base: #171336;
    --bg-mid: #201B4A;
    --bg-elev: #252059;
    --surface: rgba(31, 26, 70, 0.80);
    --surface-solid: #211C4C;
    --surface-input: #1A163D;
    --border: rgba(196, 181, 253, 0.24);
    --border-strong: rgba(196, 181, 253, 0.45);
    --violet: #A78BFA;
    --lavender: #D4CBFF;
    --pink: #E879F9;
    --sky: #7DD3FC;
    --gold: #FCD34D;
    --text: #F4F2FF;
    --text-muted: #C9C1F5;
    --text-dim: #A59ED6;
    --radius: 2px;
    --font-sans: "Inter", "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    --font-mono: "JetBrains Mono", "Fira Code", "Cascadia Code", ui-monospace, SFMono-Regular, Menlo, monospace;
}
.stApp {
    background:
        radial-gradient(ellipse 75% 55% at 80% 10%, rgba(167, 139, 250, 0.26) 0%, transparent 58%),
        radial-gradient(ellipse 60% 50% at 15% 20%, rgba(125, 211, 252, 0.14) 0%, transparent 55%),
        radial-gradient(ellipse 55% 45% at 65% 88%, rgba(232, 121, 249, 0.14) 0%, transparent 58%),
        linear-gradient(155deg, #171336 0%, #1F1A49 48%, #27215C 100%);
    background-attachment: fixed;
    color: var(--text);
    font-family: var(--font-sans);
}
.stApp::after {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
        radial-gradient(1.2px 1.2px at 8% 22%, rgba(255,255,255,0.85), transparent 100%),
        radial-gradient(1.1px 1.1px at 18% 76%, rgba(196,181,253,0.80), transparent 100%),
        radial-gradient(1.4px 1.4px at 31% 14%, rgba(252,211,77,0.75), transparent 100%),
        radial-gradient(1px 1px at 44% 64%, rgba(255,255,255,0.65), transparent 100%),
        radial-gradient(1.2px 1.2px at 56% 32%, rgba(125,211,252,0.75), transparent 100%),
        radial-gradient(1px 1px at 68% 82%, rgba(240,171,252,0.70), transparent 100%),
        radial-gradient(1.4px 1.4px at 83% 26%, rgba(255,255,255,0.85), transparent 100%),
        radial-gradient(1.1px 1.1px at 92% 68%, rgba(252,211,77,0.68), transparent 100%);
    animation: pg-twinkle 6s ease-in-out infinite alternate;
}
@keyframes pg-twinkle {
    0%   { opacity: 0.35; }
    100% { opacity: 0.90; }
}
.pg-bg-galaxy {
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
    opacity: 0.85;
}
.pg-bg-galaxy svg {
    width: 100%;
    height: 100%;
    display: block;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.2rem;
}
footer {
    visibility: hidden;
}
[data-testid="stAppViewContainer"] > .main {
    position: relative;
    z-index: 1;
}
.block-container {
    max-width: 1040px;
    padding-top: 1.2rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 1.6rem !important;
    padding-right: 1.6rem !important;
}
section[data-testid="stSidebar"] {
    background: rgba(20, 16, 48, 0.92) !important;
    border-right: 1px solid var(--border);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    width: 270px !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding: 1.1rem 1rem 1.2rem 1rem;
}
.pg-side-brand {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.9rem;
}
.pg-side-title {
    font-size: 0.92rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--text);
}
.pg-side-ver {
    font-family: var(--font-mono);
    font-size: 0.65rem;
    color: var(--sky);
    border: 1px solid rgba(125, 211, 252, 0.35);
    padding: 0.1rem 0.35rem;
    border-radius: var(--radius);
}
.pg-side-label {
    font-family: var(--font-mono);
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--lavender);
    margin: 0.9rem 0 0.45rem 0;
}
.pg-step-list {
    border: 1px solid var(--border);
    background: rgba(33, 28, 76, 0.72);
    border-radius: var(--radius);
}
.pg-step {
    display: flex;
    gap: 0.6rem;
    padding: 0.58rem 0.68rem;
    border-bottom: 1px solid rgba(196, 181, 253, 0.14);
}
.pg-step:last-child {
    border-bottom: none;
}
.pg-step-num {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 700;
    color: var(--gold);
    padding-top: 0.08rem;
    min-width: 18px;
}
.pg-step-title {
    font-size: 0.80rem;
    font-weight: 650;
    color: var(--text);
    line-height: 1.2;
    margin-bottom: 0.1rem;
}
.pg-step-desc {
    font-size: 0.71rem;
    color: var(--text-dim);
    line-height: 1.32;
}
.pg-stat-grid {
    border: 1px solid var(--border);
    background: rgba(33, 28, 76, 0.72);
    border-radius: var(--radius);
    border-top: 2px solid var(--violet);
    padding: 0.7rem 0.8rem;
}
.pg-stat-value {
    font-family: var(--font-mono);
    font-size: 1.45rem;
    font-weight: 700;
    line-height: 1.1;
    color: var(--text);
}
.pg-stat-caption {
    font-size: 0.70rem;
    color: var(--text-dim);
    margin-top: 0.12rem;
    margin-bottom: 0.55rem;
}
.pg-stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.32rem 0;
    border-top: 1px solid rgba(196, 181, 253, 0.14);
    font-size: 0.72rem;
    color: var(--text-muted);
}
.pg-stat-row code {
    font-family: var(--font-mono);
    font-size: 0.69rem;
    color: var(--sky);
    background: rgba(15, 12, 40, 0.65);
    padding: 0.08rem 0.32rem;
    border: 1px solid rgba(125, 211, 252, 0.28);
    border-radius: var(--radius);
}
.pg-hero {
    display: grid;
    grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr);
    align-items: center;
    gap: 1.25rem;
    padding: 1.1rem 1.35rem;
    margin-bottom: 0.95rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 2px solid var(--violet);
    border-radius: var(--radius);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}
.pg-kicker {
    font-family: var(--font-mono);
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--sky);
    margin-bottom: 0.35rem;
}
.pg-hero h1 {
    font-size: 1.75rem;
    font-weight: 750;
    letter-spacing: -0.025em;
    line-height: 1.1;
    margin: 0 0 0.32rem 0;
    padding: 0;
    color: var(--text);
}
.pg-hero-tagline {
    font-size: 0.86rem;
    line-height: 1.42;
    color: var(--text-muted);
    margin: 0;
}
.pg-schema-panel {
    border: 1px solid rgba(196, 181, 253, 0.22);
    background: rgba(21, 17, 50, 0.78);
    border-radius: var(--radius);
    padding: 0.45rem 0.65rem 0.35rem 0.65rem;
    min-width: 0;
}
.pg-schema-cap {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 0.61rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-dim);
    margin-bottom: 0.15rem;
}
.pg-schema-cap span:last-child {
    color: var(--gold);
}
div[data-testid="stTextInput"] {
    margin-bottom: -0.35rem;
}
div[data-testid="stTextInput"] label p {
    font-family: var(--font-mono) !important;
    font-size: 0.68rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--lavender) !important;
}
div[data-testid="stTextInput"] input {
    background: var(--surface-input) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
    padding: 0.56rem 0.82rem !important;
    font-size: 0.90rem !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stTextInput"] input:focus {
    border-color: var(--sky) !important;
    box-shadow: 0 0 0 2px rgba(125, 211, 252, 0.20) !important;
}
div[data-testid="stTextInput"] input::placeholder {
    color: rgba(201, 193, 245, 0.45) !important;
}
.pg-examples-label {
    font-family: var(--font-mono);
    font-size: 0.64rem;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--text-dim);
    margin: 0.55rem 0 0.28rem 0;
}
div[data-testid="stButton"] button {
    width: 100%;
    min-height: 2.05rem;
    padding: 0.34rem 0.62rem !important;
    text-align: left;
    justify-content: flex-start;
    background: rgba(37, 32, 89, 0.58) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: #ECE9FF !important;
    font-size: 0.76rem !important;
    font-weight: 500 !important;
    line-height: 1.25 !important;
    transition: background 0.15s ease, border-color 0.15s ease !important;
}
div[data-testid="stButton"] button:hover {
    background: rgba(167, 139, 250, 0.24) !important;
    border-color: var(--violet) !important;
    color: #FFFFFF !important;
}
.pg-section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.3rem;
    margin: 1.15rem 0 0.6rem 0;
}
.pg-section-title {
    font-family: var(--font-mono);
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: var(--text);
}
.pg-section-sub {
    font-family: var(--font-mono);
    font-size: 0.67rem;
    color: var(--sky);
}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .pg-answer-marker) {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--sky);
    border-radius: var(--radius);
    padding: 0.85rem 1.1rem 0.75rem 1.1rem;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .pg-answer-marker) p {
    color: var(--text);
    font-size: 0.90rem;
    line-height: 1.58;
    margin-bottom: 0.35rem;
}
.pg-answer-marker {
    display: none;
}
.pg-source-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--violet);
    border-radius: var(--radius);
    padding: 0.72rem 0.95rem;
    margin-bottom: 0.52rem;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    transition: border-color 0.15s ease, background 0.15s ease;
}
.pg-source-card:hover {
    background: rgba(39, 33, 88, 0.90);
    border-color: var(--border-strong);
    border-left-color: var(--gold);
}
.pg-source-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.42rem;
}
.pg-source-head {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    flex: 1;
    min-width: 0;
}
.pg-rank {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--gold);
    flex-shrink: 0;
}
.pg-source-title {
    font-size: 0.90rem;
    font-weight: 650;
    line-height: 1.3;
    color: var(--text);
}
.pg-arxiv-link {
    flex-shrink: 0;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    font-weight: 600;
    text-decoration: none !important;
    color: var(--sky) !important;
    border: 1px solid rgba(125, 211, 252, 0.35);
    background: rgba(125, 211, 252, 0.08);
    padding: 0.18rem 0.5rem;
    border-radius: var(--radius);
    transition: background 0.15s ease, border-color 0.15s ease;
}
.pg-arxiv-link:hover {
    background: rgba(125, 211, 252, 0.22);
    border-color: var(--sky);
    color: #FFFFFF !important;
}
.pg-sim-row {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.46rem;
}
.pg-sim-label {
    font-family: var(--font-mono);
    font-size: 0.64rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--text-dim);
    min-width: 44px;
}
.pg-sim-track {
    flex: 1;
    height: 4px;
    background: rgba(15, 12, 38, 0.80);
    border: 1px solid rgba(196, 181, 253, 0.16);
    overflow: hidden;
}
.pg-sim-fill {
    height: 100%;
    background: linear-gradient(90deg, #7DD3FC 0%, #A78BFA 55%, #FCD34D 100%);
}
.pg-sim-val {
    font-family: var(--font-mono);
    font-size: 0.70rem;
    font-weight: 700;
    color: var(--gold);
    min-width: 30px;
    text-align: right;
}
.pg-meta-inline {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.34rem;
}
.pg-topic-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.12rem 0.46rem;
    border-radius: var(--radius);
    font-size: 0.69rem;
    font-weight: 600;
    border: 1px solid;
}
.pg-chip {
    display: inline-flex;
    align-items: center;
    padding: 0.11rem 0.42rem;
    border-radius: var(--radius);
    font-size: 0.69rem;
    color: #ECE9FF;
    background: rgba(19, 15, 45, 0.65);
    border: 1px solid rgba(196, 181, 253, 0.22);
}
.pg-chip-cat {
    font-family: var(--font-mono);
    font-size: 0.66rem;
    color: var(--sky);
    background: rgba(125, 211, 252, 0.08);
    border-color: rgba(125, 211, 252, 0.30);
}
.pg-meta-sep {
    color: rgba(196, 181, 253, 0.32);
    font-size: 0.70rem;
    margin: 0 0.08rem;
}
div[data-testid="stSpinner"] p {
    color: var(--lavender) !important;
    font-size: 0.85rem;
}
@media (max-width: 820px) {
    .block-container {
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }
    .pg-hero {
        grid-template-columns: 1fr;
        padding: 0.9rem 1rem;
        gap: 0.75rem;
    }
    .pg-hero h1 {
        font-size: 1.45rem;
    }
    .pg-source-top {
        flex-direction: column;
        gap: 0.4rem;
    }
}
@media (prefers-reduced-motion: reduce) {
    .stApp::after {
        animation: none !important;
    }
}
</style>
        """
    )


def _render_bg_galaxy() -> None:
    _render_html(
        """
<div class="pg-bg-galaxy" aria-hidden="true">
<svg viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
<defs>
<radialGradient id="bgGalCore" cx="50%" cy="50%" r="50%">
<stop offset="0%" stop-color="#FCD34D" stop-opacity="0.22"/>
<stop offset="30%" stop-color="#E879F9" stop-opacity="0.14"/>
<stop offset="65%" stop-color="#8B5CF6" stop-opacity="0.08"/>
<stop offset="100%" stop-color="#171336" stop-opacity="0"/>
</radialGradient>
<linearGradient id="bgArm1" x1="0%" y1="0%" x2="100%" y2="100%">
<stop offset="0%" stop-color="#FCD34D" stop-opacity="0.34"/>
<stop offset="45%" stop-color="#E879F9" stop-opacity="0.24"/>
<stop offset="100%" stop-color="#7DD3FC" stop-opacity="0"/>
</linearGradient>
<linearGradient id="bgArm2" x1="100%" y1="100%" x2="0%" y2="0%">
<stop offset="0%" stop-color="#C4B5FD" stop-opacity="0.32"/>
<stop offset="50%" stop-color="#7DD3FC" stop-opacity="0.22"/>
<stop offset="100%" stop-color="#A78BFA" stop-opacity="0"/>
</linearGradient>
<filter id="bgSoftBlur" x="-30%" y="-30%" width="160%" height="160%">
<feGaussianBlur stdDeviation="12"/>
</filter>
</defs>
<g transform="translate(1060, 390) rotate(-24) scale(1.18, 0.56)">
<circle r="430" fill="none" stroke="#C4B5FD" stroke-opacity="0.08" stroke-width="1"/>
<circle r="330" fill="none" stroke="#7DD3FC" stroke-opacity="0.09" stroke-width="1" stroke-dasharray="6 10"/>
<circle r="220" fill="none" stroke="#E879F9" stroke-opacity="0.10" stroke-width="1"/>
<g filter="url(#bgSoftBlur)">
<path d="M 0,0 C 90,-25 160,40 135,135 C 100,255 -85,320 -240,260 C -390,200 -460,30 -420,-120" fill="none" stroke="url(#bgArm1)" stroke-width="38" stroke-linecap="round"/>
<path d="M 0,0 C -90,25 -160,-40 -135,-135 C -100,-255 85,-320 240,-260 C 390,-200 460,-30 420,120" fill="none" stroke="url(#bgArm2)" stroke-width="38" stroke-linecap="round"/>
</g>
<path d="M 0,0 C 80,-20 145,38 122,124 C 90,234 -78,292 -218,238 C -356,184 -420,28 -384,-108" fill="none" stroke="url(#bgArm1)" stroke-width="1.6" stroke-linecap="round"/>
<path d="M 0,0 C -80,20 -145,-38 -122,-124 C -90,-234 78,-292 218,-238 C 356,-184 420,-28 384,108" fill="none" stroke="url(#bgArm2)" stroke-width="1.6" stroke-linecap="round"/>
<circle r="260" fill="url(#bgGalCore)"/>
<circle r="18" fill="#FDE68A" fill-opacity="0.24"/>
</g>
<g stroke="#C4B5FD" stroke-opacity="0.12" stroke-width="1">
<line x1="120" y1="680" x2="210" y2="610"/>
<line x1="210" y1="610" x2="315" y2="655"/>
<line x1="210" y1="610" x2="180" y2="510"/>
</g>
<circle cx="120" cy="680" r="2.2" fill="#C4B5FD" fill-opacity="0.45"/>
<circle cx="210" cy="610" r="2.6" fill="#7DD3FC" fill-opacity="0.55"/>
<circle cx="315" cy="655" r="2.0" fill="#FCD34D" fill-opacity="0.50"/>
<circle cx="180" cy="510" r="1.8" fill="#E879F9" fill-opacity="0.42"/>
</svg>
</div>
        """
    )


def _render_hero() -> None:
    _render_html(
        """
<div class="pg-hero">
<div>
<div class="pg-kicker">Semantic Search · Neo4j Graph · Local LLM</div>
<h1>Paper Galaxy</h1>
<p class="pg-hero-tagline">Query AI research by meaning, pull structured relationships from Neo4j, and read streamed answers with source citations.</p>
</div>
<div class="pg-schema-panel" aria-label="Neo4j Graph Schema">
<div class="pg-schema-cap"><span>Neo4j Graph Schema</span><span>bolt:7687</span></div>
<svg viewBox="0 0 360 88" width="100%" height="76" xmlns="http://www.w3.org/2000/svg">
<defs>
<marker id="pgArr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
<path d="M 0 1 L 7 4 L 0 7 z" fill="#C4B5FD"/>
</marker>
</defs>
<line x1="78" y1="44" x2="139" y2="44" stroke="#C4B5FD" stroke-width="1.3" marker-end="url(#pgArr)"/>
<line x1="210" y1="36" x2="269" y2="21" stroke="#7DD3FC" stroke-width="1.3" marker-end="url(#pgArr)"/>
<line x1="210" y1="52" x2="269" y2="67" stroke="#E879F9" stroke-width="1.3" marker-end="url(#pgArr)"/>
<text x="108" y="37" fill="#C9C1F5" font-size="7.5" font-family="ui-monospace, Menlo, monospace" text-anchor="middle">:WROTE</text>
<text x="239" y="20" fill="#7DD3FC" font-size="7" font-family="ui-monospace, Menlo, monospace" text-anchor="middle">:IN_TOPIC</text>
<text x="239" y="75" fill="#F0ABFC" font-size="7" font-family="ui-monospace, Menlo, monospace" text-anchor="middle">:IN_CAT</text>
<rect x="8" y="31" width="68" height="26" rx="2" fill="#2A2463" stroke="#FCD34D" stroke-width="1.3"/>
<circle cx="19" cy="44" r="3" fill="#FCD34D"/>
<text x="27" y="47" fill="#F4F2FF" font-size="9.5" font-weight="600" font-family="system-ui, sans-serif">Author</text>
<rect x="142" y="29" width="68" height="30" rx="2" fill="#322A7A" stroke="#A78BFA" stroke-width="1.6"/>
<circle cx="154" cy="44" r="3.5" fill="#A78BFA"/>
<text x="163" y="47.5" fill="#FFFFFF" font-size="10" font-weight="700" font-family="system-ui, sans-serif">Paper</text>
<rect x="272" y="8" width="80" height="24" rx="2" fill="#1D2F57" stroke="#7DD3FC" stroke-width="1.3"/>
<circle cx="283" cy="20" r="3" fill="#7DD3FC"/>
<text x="292" y="23" fill="#E0F2FE" font-size="9.5" font-weight="600" font-family="system-ui, sans-serif">Topic</text>
<rect x="272" y="56" width="80" height="24" rx="2" fill="#381E5C" stroke="#E879F9" stroke-width="1.3"/>
<circle cx="283" cy="68" r="3" fill="#E879F9"/>
<text x="292" y="71" fill="#FAE8FF" font-size="9.2" font-weight="600" font-family="system-ui, sans-serif">Category</text>
</svg>
</div>
</div>
        """
    )


def _render_sidebar(num_papers: int) -> None:
    with st.sidebar:
        _render_html(
            """
<div class="pg-side-brand">
<span class="pg-side-title">Paper Galaxy</span>
<span class="pg-side-ver">RAG + GRAPH</span>
</div>
<div class="pg-side-label">How it works</div>
<div class="pg-step-list">
<div class="pg-step">
<div class="pg-step-num">01</div>
<div>
<div class="pg-step-title">Search by meaning</div>
<div class="pg-step-desc">MiniLM embeddings + cosine similarity return top 5 papers.</div>
</div>
</div>
<div class="pg-step">
<div class="pg-step-num">02</div>
<div>
<div class="pg-step-title">Graph facts from Neo4j</div>
<div class="pg-step-desc">Fetches topic, authors, and arXiv categories via Cypher.</div>
</div>
</div>
<div class="pg-step">
<div class="pg-step-num">03</div>
<div>
<div class="pg-step-title">Local LLM (Ollama)</div>
<div class="pg-step-desc">Streams a cited answer grounded in those 5 abstracts.</div>
</div>
</div>
</div>
            """
        )

        _render_html(
            f"""
<div class="pg-side-label">Index stats</div>
<div class="pg-stat-grid">
<div class="pg-stat-value">{num_papers:,}</div>
<div class="pg-stat-caption">indexed arXiv papers</div>
<div class="pg-stat-row"><span>LLM</span><code>{html.escape(MODEL)}</code></div>
<div class="pg-stat-row"><span>Encoder</span><code>MiniLM-L6-v2</code></div>
<div class="pg-stat-row"><span>Top-K</span><code>5</code></div>
</div>
            """
        )


def _render_source_card(rank: int, paper, score: float, graph_row) -> None:
    title = html.escape(str(paper["title"]))
    paper_id = html.escape(str(paper["id"]))
    pct = max(0, min(100, int(round(score * 100))))

    meta_tokens = []
    if graph_row:
        topic_raw = str(graph_row["topic"]) if graph_row["topic"] else "Uncategorized"
        t_style = _topic_style(topic_raw)
        meta_tokens.append(
            f'<span class="pg-topic-badge" style="{t_style}">{html.escape(topic_raw)}</span>'
        )

        authors = [a for a in (graph_row["authors"] or []) if a]
        if authors:
            meta_tokens.append('<span class="pg-meta-sep">|</span>')
            meta_tokens.extend(
                f'<span class="pg-chip">{html.escape(str(a))}</span>' for a in authors
            )

        cats = [c for c in (graph_row["cats"] or []) if c]
        if cats:
            meta_tokens.append('<span class="pg-meta-sep">|</span>')
            meta_tokens.extend(
                f'<span class="pg-chip pg-chip-cat">{html.escape(str(c))}</span>'
                for c in cats
            )

    meta_html = "".join(meta_tokens)

    _render_html(
        f"""
<div class="pg-source-card">
<div class="pg-source-top">
<div class="pg-source-head">
<span class="pg-rank">[{rank}]</span>
<span class="pg-source-title">{title}</span>
</div>
<a class="pg-arxiv-link" href="https://arxiv.org/abs/{paper_id}" target="_blank" rel="noopener noreferrer">arXiv:{paper_id} ↗</a>
</div>
<div class="pg-sim-row">
<span class="pg-sim-label">Match</span>
<div class="pg-sim-track"><div class="pg-sim-fill" style="width:{pct}%;"></div></div>
<span class="pg-sim-val">{score:.2f}</span>
</div>
<div class="pg-meta-inline">{meta_html}</div>
</div>
        """
    )


st.set_page_config(
    page_title="Paper Galaxy",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)
_inject_galaxy_css()
_render_bg_galaxy()
_render_hero()

with st.spinner("Loading data (only the first time)..."):
    emb, df, model, driver = load_all()

_render_sidebar(len(df))

question = st.text_input(
    "Research question",
    key="question_input",
    placeholder="How do robots learn to manipulate objects?",
)

_render_html('<div class="pg-examples-label">Examples</div>')
ex_cols = st.columns(4)
for idx, eq in enumerate(EXAMPLE_QUESTIONS):
    with ex_cols[idx]:
        st.button(
            eq,
            key=f"example_q_{idx}",
            on_click=_set_example_question,
            args=(eq,),
        )

if question:
    # 1. search by meaning
    q = model.encode(question, normalize_embeddings=True)
    scores = util.cos_sim(q, emb)[0]
    top = scores.argsort(descending=True)[:5]
    papers = [df.iloc[int(i)] for i in top]

    # 2. facts from the graph
    facts = graph_facts(driver, [p["id"] for p in papers])

    # 3. answer from the local LLM (streamed)
    context = ""
    for n, p in enumerate(papers, start=1):
        context += f"[{n}] {p['title']}\n{p['abstract'][:CONTEXT_CHARS]}\n\n"

    def token_stream():
        stream = ollama.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user",
                 "content": f"Papers:\n{context}\nQuestion: {question}"},
            ],
            stream=True,
        )
        for chunk in stream:
            yield chunk["message"]["content"]

    _render_html(
        f'<div class="pg-section-head"><span class="pg-section-title">Answer</span><span class="pg-section-sub">{html.escape(MODEL)} · streamed</span></div>'
    )
    with st.container():
        _render_html('<span class="pg-answer-marker"></span>')
        st.write_stream(token_stream())

    # 4. sources as cards
    _render_html(
        '<div class="pg-section-head"><span class="pg-section-title">Sources</span><span class="pg-section-sub">top 5 cosine matches</span></div>'
    )
    for n, (i, p) in enumerate(zip(top, papers), start=1):
        g = facts.get(p["id"])
        _render_source_card(n, p, float(scores[i]), g)