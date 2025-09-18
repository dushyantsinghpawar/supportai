import os
import time
import pathlib
import yaml
from typing import Any, Dict, List, Optional, Tuple
import requests
import streamlit as st
from datetime import datetime

# --- Configuration ---
ROOT = pathlib.Path(__file__).resolve().parent
CSS = (ROOT / "theme.css").read_text() if (ROOT / "theme.css").exists() else ""

EXAMPLE_QUESTIONS = [
    "Summarize the methodology and list key contributions of the uploaded paper.",
    "What datasets and baselines does the paper use?",
    "What are the main limitations and future work?",
    "Compare the results with state-of-the-art methods.",
    "What are the key technical innovations in this work?",
]

def _load_yaml_if_exists(p: pathlib.Path) -> Dict[str, Any]:
    if not p.exists():
        return {}
    try:
        return yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError:
        st.warning(f"Invalid YAML in {p.name}. Using defaults.")
        return {}

def load_config() -> Dict[str, Any]:
    default_config = {
        "app": {
            "title": "SupportAI",
            "subtitle": "Ask documents. Get cited answers.",
            "api_url": os.getenv("SUPPORTAI_API_URL", "http://127.0.0.1:8000"),
            "max_file_size_mb": 200,
            "supported_formats": ["pdf", "txt", "md", "docx"]
        },
        "branding": {
            "accent_color": "#2563eb",
            "success_color": "#10b981",
            "error_color": "#ef4444",
            "warning_color": "#f59e0b"
        },
        "defaults": {
            "k": 4,
            "use_bm25": True,
            "use_reranker": True,
            "show_scores": False,
            "debug": False,
            "max_history": 50
        }
    }
    user = {}
    user.update(_load_yaml_if_exists(ROOT / "config.yml"))
    user.update(_load_yaml_if_exists(ROOT / "config.yaml"))
    for section in default_config:
        if isinstance(user.get(section), dict):
            default_config[section].update(user[section])
    return default_config

# --- API client ---
class APIClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self._health_cache = {"status": None, "timestamp": 0}

    def health_check(self, use_cache: bool = True) -> bool:
        now = time.time()
        if use_cache and self._health_cache["timestamp"] > now - 30:
            return self._health_cache["status"]
        try:
            r = self.session.get(f"{self.base_url}/health", timeout=5)
            status = r.ok
        except requests.RequestException:
            status = False
        self._health_cache = {"status": status, "timestamp": now}
        return status

    def get_config(self) -> Dict[str, Any]:
        try:
            r = self.session.get(f"{self.base_url}/config", timeout=6)
            if r.ok:
                return r.json()
        except requests.RequestException:
            pass
        return {}

    def get_documents(self) -> Dict[str, Any]:
        for path in ("/data", "/documents"):
            try:
                r = self.session.get(f"{self.base_url}{path}", timeout=8)
                if r.ok:
                    return r.json()
            except requests.RequestException:
                continue
        return {"documents": [], "count": 0}

    def delete_document(self, doc_id: str) -> Tuple[bool, str]:
        for path in ("/data", "/documents"):
            try:
                r = self.session.delete(f"{self.base_url}{path}", params={"path": doc_id}, timeout=12)
                if r.ok:
                    return True, f"Deleted {doc_id}"
                try:
                    detail = r.json().get("detail")
                except Exception:
                    detail = r.text
                return False, detail or f"HTTP {r.status_code}"
            except requests.RequestException as e:
                last_err = str(e)
                continue
        return False, last_err if 'last_err' in locals() else "request failed"

    def ask(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        r = self.session.post(f"{self.base_url}/ask", json=payload, timeout=120)
        if r.status_code >= 400:
            try:
                msg = r.json()
            except Exception:
                msg = {"detail": r.text}
            raise requests.HTTPError(msg)
        res = r.json()
        res["_latency_ms"] = int((time.time() - t0) * 1000)
        return res

    def upload(self, file_obj, filename: str, doc_prefix: str = "uploads", max_pages: int = 0) -> Dict[str, Any]:
        files = {"file": (filename, file_obj, "application/octet-stream")}
        data = {"doc_prefix": doc_prefix, "max_pages": str(max_pages)}
        r = self.session.post(f"{self.base_url}/upload", files=files, data=data, timeout=300)
        if r.status_code >= 400:
            try:
                raise requests.HTTPError(r.json())
            except Exception:
                r.raise_for_status()
        return r.json()

# --- Utilities / styling ---
def apply_css(tokenized_css: str, branding: Dict[str, str]):
    css = tokenized_css
    for key, val in branding.items():
        placeholder = f"#{key.replace('_','-')}"
        css = css.replace(placeholder, val)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

def show_server_info(server_cfg: Dict[str, Any]):
    if not server_cfg:
        return
    with st.expander("Server Information", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Provider", server_cfg.get("provider", "Unknown"))
            st.metric("Documents", server_cfg.get("documents_count", 0))
        with col2:
            if server_cfg.get("gen_model_ollama"):
                st.write(f"**Generation Model**: `{server_cfg['gen_model_ollama']}`")
            if server_cfg.get("emb_model_ollama"):
                st.write(f"**Embedding Model**: `{server_cfg['emb_model_ollama']}`")
            if server_cfg.get("rerank_model"):
                st.write(f"**Reranker**: `{server_cfg['rerank_model']}`")

def show_docs_list(api: APIClient, allow_delete: bool = False):
    docs = api.get_documents()
    items: List[str] = list(docs.get("documents", []))
    if items:
        with st.expander(f"Document Library ({len(items)} documents)", expanded=False):
            for name in items:
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.write(f"• {name}")
                with col2:
                    if allow_delete and st.button("Delete", key=f"del_{name}"):
                        ok, msg = api.delete_document(name)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(f"Failed: {msg}")

def example_chips() -> Optional[str]:
    st.caption("Try these examples:")
    rows = [EXAMPLE_QUESTIONS[i:i+2] for i in range(0, len(EXAMPLE_QUESTIONS), 2)]
    picked = None
    for row_idx, row in enumerate(rows):
        cols = st.columns(len(row))
        for col_idx, ex in enumerate(row):
            if cols[col_idx].button(ex, key=f"ex_{row_idx}_{col_idx}"):
                picked = ex
    return picked

def manage_history_size(max_history: int):
    if len(st.session_state["history"]) > max_history:
        st.session_state["history"] = st.session_state["history"][-max_history:]

def export_history() -> str:
    if not st.session_state["history"]:
        return "No chat history to export."
    out = f"SupportAI Chat History - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    out += "="*60 + "\n\n"
    for i, entry in enumerate(st.session_state["history"], 1):
        out += f"Q{i}: {entry['q']}\nAnswer: {entry['data'].get('answer','')}\n\n"
    return out

def display_result(entry: Dict[str, Any], show_scores: bool, debug: bool):
    data = entry["data"]
    # Answer
    st.markdown('<div class="answer">', unsafe_allow_html=True)
    st.markdown("### Answer")
    st.markdown(data.get("answer", "_No answer_"))
    # Meta
    meta_bits = []
    if data.get("_latency_ms"):
        meta_bits.append(f"Response time: {data['_latency_ms']}ms")
    if meta_bits:
        st.caption(" • ".join(meta_bits))
    st.markdown("</div>", unsafe_allow_html=True)

    # Sources
    st.markdown("### Sources")
    cites = data.get("cites") or []
    if not cites:
        st.info("No sources found for this query.")
    else:
        for i, c in enumerate(cites, 1):
            did = c.get("doc_id", f"Document {i}")
            snip = (c.get("text") or "").replace("\n", " ")
            st.write(f"**Source {i}**: {did}")
            st.caption(snip[:500] + ("..." if len(snip) > 500 else ""))
            if show_scores:
                row = {}
                if c.get("score") is not None:
                    row["similarity"] = c["score"]
                if c.get("rerank_score") is not None:
                    row["rerank_score"] = c["rerank_score"]
                if row:
                    st.json(row)

    # Debug
    if debug:
        with st.expander("Debug info", expanded=False):
            st.json({k: v for k, v in data.items() if k != "answer"})

# --- Main ---
def main():
    cfg = load_config()
    st.set_page_config(page_title=cfg["app"]["title"], layout="wide")
    if CSS:
        apply_css(CSS, cfg["branding"])

    # Session state
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("api_url", cfg["app"]["api_url"])
    st.session_state.setdefault("current_question", EXAMPLE_QUESTIONS[0])
    manage_history_size(cfg["defaults"]["max_history"])
    api = APIClient(st.session_state["api_url"])

    # Sidebar
    with st.sidebar:
        api_input = st.text_input("API Endpoint", st.session_state["api_url"])
        if api_input.rstrip("/") != st.session_state["api_url"]:
            st.session_state["api_url"] = api_input.rstrip("/")
            api = APIClient(st.session_state["api_url"])

        healthy = api.health_check()
        if healthy:
            st.success("API Online")
            show_server_info(api.get_config())
        else:
            st.error("API Offline")

        st.divider()
        k = st.slider("Top-K", 1, 20, cfg["defaults"]["k"])
        use_bm25 = st.checkbox("Hybrid Search (BM25)", value=cfg["defaults"]["use_bm25"])
        use_reranker = st.checkbox("Cross-Encoder Reranker", value=cfg["defaults"]["use_reranker"])
        show_scores = st.checkbox("Show scores", value=cfg["defaults"]["show_scores"])
        debug = st.checkbox("Debug mode", value=cfg["defaults"]["debug"])

        st.divider()
        st.write(f"History: {len(st.session_state['history'])}")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear History"):
                st.session_state["history"].clear()
                st.success("History cleared")
        with col2:
            if st.session_state["history"]:
                st.download_button(
                    "Download History",
                    export_history(),
                    file_name=f"supportai_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                )

    # Title / subtitle
    st.markdown(f"## {cfg['app']['title']}")
    st.caption(cfg["app"]["subtitle"])

    # Documents
    show_docs_list(api, allow_delete=True)

    # Upload
    with st.expander("Upload Documents", expanded=False):
        st.markdown("**Supported formats**: " + ", ".join(cfg["app"]["supported_formats"]))
        st.markdown(f"**Max file size**: {cfg['app']['max_file_size_mb']}MB per file")
        files = st.file_uploader("Select files", type=cfg["app"]["supported_formats"], accept_multiple_files=True)
        col1, col2 = st.columns(2)
        with col1:
            max_pages = st.slider("Max pages", 0, 500, 0)
        with col2:
            doc_prefix = st.text_input("Namespace", "uploads")
        if files and st.button("Upload"):
            for f in files:
                try:
                    resp = api.upload(f.getbuffer(), f.name, doc_prefix, max_pages)
                    st.success(f"Uploaded {f.name} → {resp.get('doc_id')}")
                except Exception as e:
                    st.error(f"Failed {f.name}: {e}")

    # Examples + question input
    picked = example_chips()
    if picked:
        st.session_state["current_question"] = picked

    q = st.text_area(
        "What would you like to know?",
        value=st.session_state["current_question"],
        height=120,
        key="question_input",
        help="Ask specific questions about your uploaded documents",
    )
    # Keep session copy up to date
    if q != st.session_state["current_question"]:
        st.session_state["current_question"] = q

    # Ask button
    ask_clicked = st.button("Ask", type="primary", use_container_width=True, disabled=not healthy or not q.strip())

    # When Ask is clicked, call API and append to history
    if ask_clicked and q.strip() and healthy:
        try:
            with st.spinner("Searching and analyzing documents..."):
                data = api.ask({"question": q.strip(), "k": k, "use_bm25": use_bm25, "use_reranker": use_reranker})
            st.session_state["history"].append(
                {"q": q.strip(), "data": data, "timestamp": datetime.now().isoformat()}
            )
            st.success("Done")
        except requests.HTTPError as e:
            st.error(f"API error: {e}")
        except requests.RequestException as e:
            st.error(f"Network error: {e}")
        except Exception as e:
            st.error(f"Unexpected error: {e}")

    # ALWAYS show the latest answer if any (so it persists across reruns)
    if st.session_state["history"]:
        st.markdown("---")
        latest = st.session_state["history"][-1]
        display_result(latest, show_scores, debug)

        # Optional: show previous results
        if len(st.session_state["history"]) > 1:
            with st.expander(f"Previous Queries ({len(st.session_state['history']) - 1})", expanded=False):
                for i, entry in enumerate(reversed(st.session_state["history"][:-1]), 1):
                    st.markdown(f"**Query {len(st.session_state['history']) - i}**: {entry['q']}")
                    if st.button(f"Show Result {len(st.session_state['history']) - i}", key=f"view_{i}"):
                        display_result(entry, show_scores, debug)
                    st.markdown("---")

if __name__ == "__main__":
    main()