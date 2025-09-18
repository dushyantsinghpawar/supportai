import os
import time
import pathlib
import yaml
from typing import Any, Dict, List, Optional
import requests
import streamlit as st
from datetime import datetime
import hashlib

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
            "stream_response": False,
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
        """Check API health with optional caching to reduce API calls"""
        now = time.time()
        if use_cache and self._health_cache["timestamp"] > now - 30:  # 30s cache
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
        try:
            r = self.session.get(f"{self.base_url}/documents", timeout=8)
            if r.ok:
                return r.json()
        except requests.RequestException:
            pass
        return {"documents": [], "count": 0}

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from the corpus"""
        try:
            r = self.session.delete(f"{self.base_url}/documents/{doc_id}", timeout=10)
            return r.ok
        except requests.RequestException:
            return False

    def ask(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        try:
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
        except requests.Timeout:
            raise requests.RequestException("Request timed out. Try reducing the number of documents or simplifying your query.")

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
        p = server_cfg.get("provider", "Unknown")
        g = server_cfg.get("gen_model_ollama") or server_cfg.get("gen_model") or "—"
        e = server_cfg.get("emb_model_ollama") or server_cfg.get("emb_model") or "—"
        rrm = server_cfg.get("rerank_model", "—")
        cnt = server_cfg.get("documents_count", 0)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Provider", p)
            st.metric("Documents", cnt)
        with col2:
            if g != "—": 
                st.write(f"**Generation Model**: `{g}`")
            if e != "—": 
                st.write(f"**Embedding Model**: `{e}`")
            if rrm != "—": 
                st.write(f"**Reranker**: `{rrm}`")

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
                    if allow_delete and st.button("Delete", key=f"del_{name}", help="Delete document"):
                        if api.delete_document(name):
                            st.success(f"Deleted {name}")
                            st.rerun()
                        else:
                            st.error(f"Failed to delete {name}")

def example_chips() -> Optional[str]:
    st.caption("Try these examples:")
    
    # Create rows of buttons to fit more examples
    rows = [EXAMPLE_QUESTIONS[i:i+2] for i in range(0, len(EXAMPLE_QUESTIONS), 2)]
    picked = None
    
    for row_idx, row in enumerate(rows):
        cols = st.columns(len(row))
        for col_idx, ex in enumerate(row):
            button_key = f"ex_{row_idx}_{col_idx}"
            if cols[col_idx].button(ex, key=button_key, help=ex):
                picked = ex
                
    return picked

def format_file_size(size_bytes: int) -> str:
    """Convert bytes to human readable format"""
    if size_bytes == 0:
        return "0B"
    size_names = ["B", "KB", "MB", "GB"]
    import math
    i = int(math.floor(math.log(size_bytes, 1024)))
    p = math.pow(1024, i)
    s = round(size_bytes / p, 2)
    return f"{s} {size_names[i]}"

def validate_file(file, max_size_mb: int, supported_formats: List[str]) -> tuple[bool, str]:
    """Validate uploaded file"""
    if file.size > max_size_mb * 1024 * 1024:
        return False, f"File too large ({format_file_size(file.size)}). Max size: {max_size_mb}MB"
    
    file_ext = file.name.split('.')[-1].lower()
    if file_ext not in supported_formats:
        return False, f"Unsupported format '.{file_ext}'. Supported: {', '.join(supported_formats)}"
    
    return True, ""

def manage_history_size(max_history: int):
    """Keep history within size limits"""
    if len(st.session_state["history"]) > max_history:
        st.session_state["history"] = st.session_state["history"][-max_history:]

def export_history() -> str:
    """Export chat history as text"""
    if not st.session_state["history"]:
        return "No chat history to export."
    
    export_text = f"SupportAI Chat History - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    export_text += "=" * 60 + "\n\n"
    
    for i, entry in enumerate(st.session_state["history"], 1):
        export_text += f"Query {i}: {entry['q']}\n"
        export_text += "-" * 40 + "\n"
        export_text += f"Answer: {entry['data'].get('answer', 'No answer')}\n"
        
        cites = entry['data'].get('cites', [])
        if cites:
            export_text += "\nSources:\n"
            for j, cite in enumerate(cites, 1):
                export_text += f"{j}. {cite.get('doc_id', 'Unknown')}\n"
                if cite.get('text'):
                    export_text += f"   \"{cite['text'][:200]}...\"\n"
        export_text += "\n" + "=" * 60 + "\n\n"
    
    return export_text

def display_result(entry: Dict[str, Any], show_scores: bool, debug: bool):
    """Display a single query result"""
    data = entry["data"]
    settings = entry["settings"]
    
    # Answer section
    st.markdown('<div class="answer animate-fade-in">', unsafe_allow_html=True)
    st.markdown("### Answer")
    answer = data.get("answer", "_No answer returned_")
    st.markdown(answer)

    # Metadata
    meta_items = []
    if data.get("_latency_ms"):
        meta_items.append(f"Response time: {data['_latency_ms']}ms")
    meta_items.append(f"Top-{settings['k']} results")
    meta_items.append("Hybrid search" if settings["use_bm25"] else "Semantic search")
    meta_items.append("Reranked" if settings["use_reranker"] else "Raw results")
    
    if entry.get("timestamp"):
        try:
            ts = datetime.fromisoformat(entry["timestamp"])
            meta_items.append(f"Asked at: {ts.strftime('%H:%M:%S')}")
        except:
            pass
    
    st.markdown(f'<div class="meta">{" • ".join(meta_items)}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Sources section
    st.markdown("### Sources")
    cites = data.get("cites") or []
    if not cites:
        st.info("No sources found for this query. Try uploading relevant documents or rephrasing your question.")
    else:
        for i, c in enumerate(cites, 1):
            with st.container():
                did = c.get("doc_id", f"Document {i}")
                snip = c.get("text", "")
                
                st.markdown('<div class="cite">', unsafe_allow_html=True)
                st.markdown(f'<div class="id">**Source {i}**: {did}</div>', unsafe_allow_html=True)
                
                if snip:
                    # Truncate very long snippets
                    display_snip = snip if len(snip) <= 500 else snip[:500] + "..."
                    st.markdown(f'<div class="snippet">"{display_snip}"</div>', unsafe_allow_html=True)
                
                if show_scores:
                    score_col1, score_col2 = st.columns(2)
                    with score_col1:
                        if c.get("score") is not None:
                            st.metric("Similarity", f"{c['score']:.3f}")
                    with score_col2:
                        if c.get("rerank_score") is not None:
                            st.metric("Rerank Score", f"{c['rerank_score']:.3f}")
                
                st.markdown("</div>", unsafe_allow_html=True)

    # Debug section
    if debug:
        st.markdown("---")
        with st.expander("Debug Information", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Query Settings")
                st.json(settings)
                
                if data.get("expanded_query"):
                    st.subheader("HyDE Expanded Query")
                    st.code(data["expanded_query"], language="text")
            
            with col2:
                st.subheader("Raw API Response")
                filtered = {k: v for k, v in data.items() if k not in ["_latency_ms", "answer", "cites"]}
                st.json(filtered)

def main():
    cfg = load_config()
    st.set_page_config(
        page_title=cfg["app"]["title"],
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="collapsed",
        menu_items={
            'About': f"{cfg['app']['title']} - Document Q&A with citations"
        }
    )
    
    if CSS:
        apply_css(CSS, cfg["branding"])

    # Enhanced session state initialization
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("api_url", cfg["app"]["api_url"])
    st.session_state.setdefault("favorites", [])
    st.session_state.setdefault("current_question", "Summarize the methodology and list key contributions of the uploaded paper.")
    
    # Manage history size
    manage_history_size(cfg["defaults"]["max_history"])

    api = APIClient(st.session_state["api_url"])

    # Enhanced Sidebar
    with st.sidebar:
        st.markdown("## Configuration")
        
        # API Configuration
        api_url = st.text_input("API Endpoint", value=st.session_state["api_url"])
        if api_url.rstrip("/") != st.session_state["api_url"]:
            st.session_state["api_url"] = api_url.rstrip("/")
            api = APIClient(st.session_state["api_url"])

        # Health status with retry
        col1, col2 = st.columns([3, 1])
        with col1:
            healthy = api.health_check()
            if healthy:
                st.success("API Online")
            else:
                st.error("API Offline")
        with col2:
            if st.button("Refresh", help="Refresh status"):
                api.health_check(use_cache=False)
                st.rerun()

        if healthy:
            server_cfg = api.get_config() or {}
            show_server_info(server_cfg)
        else:
            server_cfg = {}

        st.divider()
        st.markdown("### Retrieval Settings")
        k = st.slider("Top-K Results", 1, 20, cfg["defaults"]["k"], help="Number of document chunks to retrieve")
        use_bm25 = st.checkbox("Hybrid Search (BM25)", value=cfg["defaults"]["use_bm25"], 
                              help="Combine semantic search with keyword matching")
        use_reranker = st.checkbox("Cross-Encoder Reranker", value=cfg["defaults"]["use_reranker"],
                                  help="Re-rank results for better relevance")

        st.divider()
        st.markdown("### Display Options")
        show_scores = st.checkbox("Show similarity scores", value=cfg["defaults"]["show_scores"])
        debug = st.checkbox("Debug mode", value=cfg["defaults"]["debug"])

        st.divider()
        st.markdown("### History Management")
        hist_count = len(st.session_state["history"])
        st.write(f"Queries in history: {hist_count}")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear All", help="Clear all history"):
                st.session_state["history"].clear()
                st.success("History cleared!")
        with col2:
            if hist_count > 0 and st.button("Export", help="Download history"):
                export_data = export_history()
                st.download_button(
                    "Download History",
                    export_data,
                    file_name=f"supportai_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )

    # Hero section
    st.markdown(
        f"""
        <div class="hero">
          <h1>{cfg["app"]["title"]}</h1>
          <p>{cfg["app"]["subtitle"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Document management
    show_docs_list(api, allow_delete=True)

    # Enhanced Upload panel
    with st.expander("Upload Documents", expanded=False):
        st.markdown("**Supported formats**: " + ", ".join(cfg["app"]["supported_formats"]))
        st.markdown(f"**Max file size**: {cfg['app']['max_file_size_mb']}MB per file")
        
        col1, col2 = st.columns(2)
        with col1:
            max_pages = st.slider("Process up to N pages (0 = all)", 0, 500, 0,
                                help="Limit processing to first N pages to save time/resources")
        with col2:
            doc_prefix = st.text_input("Namespace (optional)", value="uploads",
                                     help="Prefix for document IDs, useful for organization")
        
        files = st.file_uploader(
            "Select files", 
            type=cfg["app"]["supported_formats"], 
            accept_multiple_files=True,
            help=f"Max {cfg['app']['max_file_size_mb']}MB per file"
        )
        
        if files:
            # File validation and preview
            valid_files = []
            total_size = 0
            
            for f in files:
                is_valid, error_msg = validate_file(f, cfg["app"]["max_file_size_mb"], cfg["app"]["supported_formats"])
                if is_valid:
                    valid_files.append(f)
                    total_size += f.size
                else:
                    st.error(f"Error with {f.name}: {error_msg}")
            
            if valid_files:
                st.success(f"Ready to upload {len(valid_files)} valid files ({format_file_size(total_size)} total)")
                
                if st.button("Upload Documents", type="primary", disabled=not healthy):
                    if not healthy:
                        st.error("API is not reachable right now.")
                    else:
                        successes, failures = [], []
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for idx, f in enumerate(valid_files, start=1):
                            status_text.text(f"Processing {f.name}...")
                            try:
                                resp = api.upload(f.getbuffer(), f.name, doc_prefix, max_pages)
                                successes.append((f.name, resp.get("chunks_added", 0)))
                            except Exception as e:
                                failures.append((f.name, str(e)))
                            
                            progress_bar.progress(idx / len(valid_files))
                        
                        progress_bar.empty()
                        status_text.empty()

                        if successes:
                            st.success("Successfully processed:")
                            for nm, chunks in successes:
                                st.write(f"• **{nm}** → {chunks} chunks")
                        
                        if failures:
                            st.error("Failed to process:")
                            for nm, err in failures:
                                st.write(f"• **{nm}**: {err}")

    # Enhanced Query interface
    st.markdown("---")
    
    with st.container():
        # Check if an example was clicked
        picked_example = example_chips()
        if picked_example:
            st.session_state.current_question = picked_example
            st.rerun()
            
        question = st.text_area(
            "What would you like to know about your documents?",
            value=st.session_state.current_question,
            placeholder="Enter your question here...",
            height=100,
            help="Ask specific questions about your uploaded documents",
            key="question_input"
        )
        
        # Update session state when user types
        if question != st.session_state.current_question:
            st.session_state.current_question = question
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            ask_button = st.button(
                "Ask Question", 
                type="primary", 
                use_container_width=True, 
                disabled=not healthy or not question.strip()
            )

    # Enhanced Query processing
    if ask_button:
        if not question.strip():
            st.warning("Please enter a question.")
        elif not healthy:
            st.error("API is not available.")
        else:
            payload = {
                "question": question.strip(),
                "k": k,
                "use_bm25": use_bm25,
                "use_reranker": use_reranker,
            }
            
            with st.spinner("Searching and analyzing documents..."):
                try:
                    data = api.ask(payload)
                    entry = {
                        "q": question.strip(),
                        "data": data,
                        "timestamp": datetime.now().isoformat(),
                        "settings": {
                            "k": k,
                            "use_bm25": use_bm25,
                            "use_reranker": use_reranker,
                            "show_scores": show_scores,
                            "debug": debug,
                        },
                    }
                    st.session_state["history"].append(entry)
                    st.success("Analysis complete!")
                    
                except requests.HTTPError as e:
                    st.error(f"API error: {e}")
                except requests.RequestException as e:
                    st.error(f"Network error: {e}")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")

    # Enhanced Results display
    if st.session_state["history"]:
        st.markdown("---")
        
        # Show latest result prominently
        latest = st.session_state["history"][-1]
        display_result(latest, show_scores, debug)
        
        # Show history if there are multiple queries
        if len(st.session_state["history"]) > 1:
            with st.expander(f"Previous Queries ({len(st.session_state['history']) - 1})", expanded=False):
                for i, entry in enumerate(reversed(st.session_state["history"][:-1]), 1):
                    st.markdown(f"**Query {len(st.session_state['history']) - i}**: {entry['q']}")
                    if st.button(f"View Result", key=f"view_{i}"):
                        display_result(entry, show_scores, debug)
                    st.markdown("---")

if __name__ == "__main__":
    main()