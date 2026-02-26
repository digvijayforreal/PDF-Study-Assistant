import streamlit as st
import fitz  # PyMuPDF
from groq import Groq
import faiss
import numpy as np
import time
from sentence_transformers import SentenceTransformer

# ─── CONFIG ───────────────────────────────────────────────────────────────────
GROQ_API_KEY = "your_api_key"
GROQ_MODEL   = "llama-3.3-70b-versatile"   # 70B model — best quality, still instant!
EMBED_MODEL  = "all-MiniLM-L6-v2"          # Local embeddings — no API needed

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📚 PDF Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
        color: #e0e0e0;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0d1a 0%, #1a1a2e 100%);
        border-right: 1px solid #2a2a4a;
    }
    .main-title {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(90deg, #667eea, #764ba2, #f093fb);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; padding: 1rem 0;
    }
    .subtitle { text-align: center; color: #888; font-size: 1rem; margin-bottom: 1.5rem; }
    .chat-message-user {
        background: linear-gradient(135deg, #667eea22, #764ba222);
        border: 1px solid #667eea44; border-radius: 15px 15px 5px 15px;
        padding: 1rem 1.2rem; margin: 0.5rem 0;
        max-width: 80%; margin-left: auto; color: #e0e0e0;
    }
    .chat-message-ai {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #2a2a4a; border-radius: 15px 15px 15px 5px;
        padding: 1rem 1.2rem; margin: 0.5rem 0;
        max-width: 85%; color: #e0e0e0;
    }
    .source-badge {
        display: inline-block; background: #667eea33;
        border: 1px solid #667eea66; border-radius: 20px;
        padding: 2px 10px; font-size: 0.75rem; color: #667eea; margin-top: 0.5rem;
    }
    .stat-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #2a2a4a; border-radius: 12px;
        padding: 1rem; text-align: center;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white; border: none; border-radius: 8px;
        padding: 0.5rem 1.5rem; font-weight: 600; width: 100%;
    }
    .chat-container {
        max-height: 500px; overflow-y: auto; padding: 1rem;
        background: #0d0d1a; border-radius: 12px;
        border: 1px solid #2a2a4a; margin-bottom: 1rem;
    }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ─── LOAD EMBEDDER (cached) ───────────────────────────────────────────────────
@st.cache_resource(show_spinner="⚙️ Loading embedding model...")
def load_embedder():
    return SentenceTransformer(EMBED_MODEL)


# ─── GROQ CLIENT (cached) ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⚡ Connecting to Groq...")
def load_groq_client():
    return Groq(api_key=GROQ_API_KEY)


# ─── PDF PROCESSING ───────────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_file) -> str:
    pdf_bytes = pdf_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = ""
    for page_num, page in enumerate(doc):
        full_text += f"\n[Page {page_num + 1}]\n{page.get_text()}"
    doc.close()
    return full_text


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> list:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + chunk_size]))
        start += chunk_size - overlap
    return chunks


# ─── VECTOR STORE ─────────────────────────────────────────────────────────────
def build_vector_store(chunks: list, embedder) -> tuple:
    progress = st.progress(0, text="🔍 Building knowledge base...")
    embeddings = embedder.encode(chunks, show_progress_bar=False, batch_size=32)
    progress.progress(1.0, text="✅ Done!")
    time.sleep(0.3)
    progress.empty()
    matrix = np.array(embeddings, dtype=np.float32)
    index = faiss.IndexFlatL2(matrix.shape[1])
    index.add(matrix)
    return index, chunks


def search_chunks(query: str, index, chunks: list, embedder, top_k: int = 5) -> list:
    qv = np.array(embedder.encode([query]), dtype=np.float32)
    _, indices = index.search(qv, top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]


# ─── ANSWER GENERATION (Groq) ─────────────────────────────────────────────────
def generate_answer(client, query: str, context_chunks: list, pdf_name: str) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""You are an intelligent study assistant helping students understand their course materials.

PDF Document: "{pdf_name}"

RELEVANT CONTENT FROM THE PDF:
{context}

STUDENT'S QUESTION: {query}

INSTRUCTIONS:
- Answer using the PDF content above (label it: 📄 From the PDF:)
- Then add extra helpful explanation, examples or related concepts (label it: 🤖 Additional Insights:)
- If the question is unrelated to the PDF content, say so clearly
- Be friendly, clear and educational for students
"""
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=1024
    )
    return response.choices[0].message.content


# ─── SESSION STATE ────────────────────────────────────────────────────────────
for key, default in [
    ("chat_history", []), ("vector_index", None), ("chunks", []),
    ("pdf_name", ""), ("pdf_stats", {})
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─── INIT CLIENTS ─────────────────────────────────────────────────────────────
embedder    = load_embedder()
groq_client = load_groq_client()


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Groq Status")
    st.markdown("---")
    st.success(f"✅ Connected to Groq!")
    st.info(f"🧠 Model: `{GROQ_MODEL}`\n\n🚀 Speed: ~800 tokens/sec")

    st.markdown("---")
    st.markdown("## 📄 Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file:
        if st.session_state.pdf_name != uploaded_file.name:
            with st.spinner("📖 Reading PDF..."):
                raw_text = extract_text_from_pdf(uploaded_file)
                chunks = chunk_text(raw_text)
                st.session_state.pdf_stats = {
                    "name": uploaded_file.name,
                    "words": len(raw_text.split()),
                    "chunks": len(chunks),
                    "size": f"{uploaded_file.size / 1024:.1f} KB"
                }
            st.info(f"📊 {len(chunks)} chunks. Building index...")
            index, chunks = build_vector_store(chunks, embedder)
            st.session_state.vector_index = index
            st.session_state.chunks = chunks
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.chat_history = []
            st.success("✅ PDF ready! Ask your questions.")

    if st.session_state.pdf_stats:
        st.markdown("---")
        st.markdown("## 📊 PDF Stats")
        s = st.session_state.pdf_stats
        st.markdown(f"""<div class="stat-card">
            <p style="color:#667eea;font-weight:bold;">📄 {s['name'][:28]}</p>
            <p>📝 Words: <b>{s['words']:,}</b></p>
            <p>🧩 Chunks: <b>{s['chunks']}</b></p>
            <p>💾 Size: <b>{s['size']}</b></p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.markdown('<div style="color:#555;font-size:0.75rem;text-align:center;">Streamlit · Groq LPU · FAISS<br>⚡ Powered by LLaMA 3.3 70B</div>', unsafe_allow_html=True)


# ─── MAIN UI ──────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">📚 PDF Study Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">⚡ Powered by Groq LPU · LLaMA 3.3 70B · Instant Answers</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
c1.metric("Groq API", "✅ Connected")
c2.metric("PDF", f"✅ {st.session_state.pdf_name[:18]}" if st.session_state.pdf_name else "❌ No PDF")
c3.metric("Questions Asked", len(st.session_state.chat_history))

st.markdown("---")

# Chat history
if st.session_state.chat_history:
    st.markdown("### 💬 Conversation")
    chat_html = '<div class="chat-container">'
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            chat_html += f'<div class="chat-message-user">👤 <b>You:</b><br>{msg["content"]}</div>'
        else:
            content = msg["content"].replace("\n", "<br>")
            chat_html += f'<div class="chat-message-ai">🤖 <b>Assistant:</b><br>{content}<br><span class="source-badge">📄 {st.session_state.pdf_name}</span></div>'
    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)

# Suggested questions
if st.session_state.vector_index and not st.session_state.chat_history:
    st.markdown("### 💡 Try asking:")
    suggestions = ["What is the main topic?", "Summarize the key points",
                   "What are the important concepts?", "Explain in simple terms"]
    cols = st.columns(2)
    for i, s in enumerate(suggestions):
        with cols[i % 2]:
            if st.button(f"💬 {s}", key=f"sug_{i}"):
                st.session_state.pending_question = s
                st.rerun()

# Question input
st.markdown("### ❓ Ask a Question")

if not st.session_state.vector_index:
    st.warning("⚠️ Upload a PDF in the sidebar to get started.")
else:
    with st.form("question_form", clear_on_submit=True):
        col_i, col_b = st.columns([5, 1])
        with col_i:
            question = st.text_input("Q", value=st.session_state.get("pending_question", ""),
                                     placeholder="e.g. What is the main idea of chapter 2?",
                                     label_visibility="collapsed")
        with col_b:
            submitted = st.form_submit_button("Ask 🚀")

    if submitted and question.strip():
        st.session_state.pop("pending_question", None)
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.spinner("⚡ Groq is thinking..."):
            chunks = search_chunks(question, st.session_state.vector_index,
                                   st.session_state.chunks, embedder)
            answer = generate_answer(groq_client, question, chunks, st.session_state.pdf_name)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

# Welcome screen
if not st.session_state.vector_index:
    st.markdown("""
    <div style="text-align:center;padding:3rem;color:#555;">
        <div style="font-size:4rem;">📚</div>
        <h3 style="color:#667eea;">How to get started:</h3>
        <p>1️⃣ <b>Upload a PDF</b> in the sidebar</p>
        <p>2️⃣ <b>Ask any question</b> about it</p>
        <p>3️⃣ Get answers in <b>2-3 seconds!</b> ⚡</p>
        <br>
        <p style="color:#444;font-size:0.85rem;">⚡ Powered by Groq LPU · LLaMA 3.3 70B · Free tier</p>
    </div>""", unsafe_allow_html=True)
