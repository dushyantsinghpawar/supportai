import os
import re
import sys
import pathlib

import streamlit as st

# Make the repo root importable regardless of how Streamlit was launched
# (needed for standalone mode, which imports the `app` package directly).
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# If API_URL is set, this UI calls a separately-hosted FastAPI backend (local dev).
# If unset (e.g. a single-process Hugging Face Space), it runs the RAG pipeline
# in-process instead, so only one service needs to be deployed.
API_URL = os.getenv("API_URL", "").strip()

EXAMPLE_QUESTIONS = [
    "How can students appeal academic probation?",
    "What GPA do I need to keep my FAFSA aid?",
    "Do I need a VPN to access library databases off campus?",
    "What's the difference between a grade appeal and a probation appeal?",
]

CITATION_RE = re.compile(r"[\[(]([\w./\-]+#chunk\d+)[\])]")

st.set_page_config(page_title="SupportAI", page_icon="🎓", layout="centered")

st.markdown(
    """
    <style>
      #MainMenu, footer {visibility: hidden;}
      .hero {
          background: linear-gradient(135deg, #2B3A8F 0%, #5468D4 100%);
          padding: 1.75rem 2rem;
          border-radius: 14px;
          color: white;
          margin-bottom: 1.25rem;
      }
      .hero h1 { margin: 0; font-size: 2rem; }
      .hero p { margin: 0.35rem 0 0.75rem 0; opacity: 0.9; }
      .badge {
          display: inline-block;
          background: rgba(255,255,255,0.18);
          border-radius: 999px;
          padding: 0.2rem 0.7rem;
          margin: 0.15rem 0.3rem 0.15rem 0;
          font-size: 0.78rem;
      }
      .stButton>button { border-radius: 10px; }
    </style>
    <div class="hero">
      <h1>🎓 SupportAI</h1>
      <p>Ask about academic policies — probation appeals, financial aid, registration, housing, and more.</p>
      <span class="badge">Hybrid retrieval (BM25 + dense)</span>
      <span class="badge">Cross-encoder rerank</span>
      <span class="badge">Grounded citations</span>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Building corpus and index (first run only)...")
def _load_standalone_pipeline():
    from app.ingest import load_texts, chunk_text
    from app.rag_pipeline import RAGPipeline

    chunked = []
    for doc_id, text in load_texts():
        for i, chunk in enumerate(chunk_text(text)):
            chunked.append((f"{doc_id}#chunk{i + 1}", chunk))
    return RAGPipeline(chunked)


def ask(question: str, k: int) -> dict:
    if API_URL:
        import requests

        r = requests.post(f"{API_URL}/ask", json={"question": question, "k": k}, timeout=120)
        r.raise_for_status()
        return r.json()

    pipe = _load_standalone_pipeline()
    answer, expanded_query, cites = pipe.ask(question, k=k)
    return {"answer": answer, "expanded_query": expanded_query, "cites": cites}


def humanize_doc_id(doc_id: str) -> str:
    name = doc_id.split("#")[0].rsplit(".", 1)[0]
    return name.replace("_", " ").replace("-", " ").title()


def citation_order(cites: list) -> list:
    """Unique doc_ids in first-seen (= relevance) order."""
    order = []
    for c in cites:
        if c["doc_id"] not in order:
            order.append(c["doc_id"])
    return order


def clean_answer(answer: str, cites: list) -> str:
    """Replace raw [doc_id#chunkN] markers with friendly [n] numbers, in citation order."""
    index_of = {doc_id: i + 1 for i, doc_id in enumerate(citation_order(cites))}

    def _sub(match):
        n = index_of.get(match.group(1))
        return f"**[{n}]**" if n else ""

    return CITATION_RE.sub(_sub, answer)


def render_sources(cites: list, show_technical: bool):
    if not cites:
        return
    order = citation_order(cites)
    by_doc = {c["doc_id"]: c for c in cites}
    with st.expander(f"Sources ({len(order)})"):
        for i, doc_id in enumerate(order, start=1):
            c = by_doc[doc_id]
            with st.container(border=True):
                st.markdown(f"**[{i}] {humanize_doc_id(doc_id)}**")
                st.write(c["text"])
                if show_technical:
                    extra = f" · rerank={c['rerank_score']:.3f}" if c.get("rerank_score") is not None else ""
                    st.caption(f"`{doc_id}` · score={c.get('score', 0):.3f}{extra}")


# ---- Sidebar ----
with st.sidebar:
    st.subheader("Settings")
    k = st.slider("Sources to retrieve", 1, 6, 4)
    show_technical = st.checkbox("Show retrieval details", value=False)
    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

# ---- Empty-state example questions (main area, only before first message) ----
if not st.session_state["messages"]:
    st.caption("Try an example:")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLE_QUESTIONS):
        if cols[i % 2].button(ex, use_container_width=True, key=f"ex_{i}"):
            st.session_state["pending_prompt"] = ex
            st.rerun()

# ---- Chat history ----
for msg in st.session_state["messages"]:
    avatar = "🎓" if msg["role"] == "assistant" else "🙋"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "assistant":
            st.markdown(clean_answer(msg["content"], msg.get("cites", [])))
            if show_technical and msg.get("expanded_query"):
                with st.expander("How I searched (HyDE expanded query)"):
                    st.write(msg["expanded_query"])
            render_sources(msg.get("cites", []), show_technical)
        else:
            st.markdown(msg["content"])

prompt = st.chat_input("Ask a question about academic policies...")
if not prompt and st.session_state.get("pending_prompt"):
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🙋"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🎓"):
        try:
            with st.spinner("Searching policies and composing an answer..."):
                data = ask(prompt, k)
            st.markdown(clean_answer(data["answer"], data.get("cites", [])))
            if show_technical and data.get("expanded_query"):
                with st.expander("How I searched (HyDE expanded query)"):
                    st.write(data["expanded_query"])
            render_sources(data.get("cites", []), show_technical)
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": data["answer"],
                    "expanded_query": data.get("expanded_query", ""),
                    "cites": data.get("cites", []),
                }
            )
        except Exception as e:
            st.error(str(e))
