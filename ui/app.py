import streamlit as st
import requests
from textwrap import dedent

st.set_page_config(page_title="SupportAI Demo", layout="centered")
st.title("SupportAI (Ollama/Gemini)")

st.caption("RAG with FAISS + HyDE prompting + citations. Provider selected via .env")

q = st.text_input("Ask a question", value="How can students appeal academic probation?")
k = st.slider("Citations", 1, 6, 4)

if st.button("Ask"):
    try:
        r = requests.post("http://localhost:8000/ask", json={"question": q, "k": k}, timeout=120)
        r.raise_for_status()
        data = r.json()

        st.subheader("Answer")
        st.code(data["answer"])

        with st.expander("Expanded Query (HyDE)"):
            st.write(data.get("expanded_query") or "")

        st.subheader("Citations")
        for c in data["cites"]:
            st.write(f"**{c['doc_id']}**  ·  score={c['score']:.2f}")
            st.write(dedent(c["text"]))
            st.markdown('---')
    except Exception as e:
        st.error(str(e))