import streamlit as st
import re
import textwrap
import os
from retriever import RAG

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(page_title="⛏ Mining Knowledge Chatbot", layout="wide")
st.markdown(
    """
    <style>
    .user-bubble {
        background-color: #2b313e;
        color: white;
        padding: 10px;
        border-radius: 15px;
        margin: 8px 0px 8px 100px;
        text-align: right;
    }
    .bot-bubble {
        background-color: #40475a;
        color: white;
        padding: 10px;
        border-radius: 15px;
        margin: 8px 100px 8px 0px;
        text-align: left;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 40px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("⛏ Mining Knowledge Chatbot")

# ------------------------------
# INITIALIZE RAG + CHAT HISTORY
# ------------------------------
if 'rag' not in st.session_state:
    with st.spinner("⚙️ Loading models... please wait (only first time)"):
        st.session_state.rag = RAG()

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []  # list of (user, bot)


# ------------------------------
# FUNCTIONS
# ------------------------------
def clean_text(ans):
    """Make answers neat and readable."""
    ans = re.sub(r'(\d+\.)', r'\n\n\1 ', ans)
    ans = re.sub(r'\s+', ' ', ans).strip()
    ans = re.sub(r'\.\s*', '.\n\n', ans)
    ans = textwrap.fill(ans, width=90)
    return ans


def format_answer_points(text):
    """
    Make chatbot answers clear, complete, and point-wise.
    Formats main points neatly and separates the explanation.
    """
    if not text or not text.strip():
        return ""

    text = re.sub(r'\s+', ' ', text).strip()

    explanation_part = ""
    if "Explanation:" in text:
        text, explanation_part = text.split("Explanation:", 1)
        explanation_part = explanation_part.strip()

    points = re.split(r'(?:(?<=\n)|\s)(?:\d+\.|\•|\-)\s*', text)
    points = [p.strip() for p in points if p.strip()]

    cleaned_points = []
    for p in points:
        p = re.sub(r'^[A-Z]:\s*', '', p)
        p = p.strip(" -:;,")
        cleaned_points.append(p)

    cleaned_points = cleaned_points[:10]

    result = ""
    for i, p in enumerate(cleaned_points, start=1):
        result += f"🟢 **{i}.** {p}\n\n"

    if explanation_part:
        result += f"**🟢 Explanation:** {explanation_part}"

    return result.strip()


# ------------------------------
# 📁 DOCUMENT UPLOADER
# ------------------------------
st.sidebar.header("📚 Add More Documents")
uploaded_files = st.sidebar.file_uploader(
    "Upload files (.pdf, .docx, .txt)", 
    type=["pdf", "docx", "txt"], 
    accept_multiple_files=True
)

if uploaded_files:
    data_folder = "data"
    os.makedirs(data_folder, exist_ok=True)
    for file in uploaded_files:
        temp_path = os.path.join(data_folder, file.name)
        with open(temp_path, "wb") as f:
            f.write(file.getbuffer())
    st.sidebar.success("✅ Files uploaded successfully! Please rebuild embeddings.")
    if st.sidebar.button("⚙️ Rebuild Knowledge Base"):
        os.system("python ingest.py")
        st.sidebar.success("✅ Knowledge base updated! Refresh the app.")


# ------------------------------
# 💬 TEXT INPUT ONLY
# ------------------------------
query = st.text_input("💬 Ask your question:", placeholder="Type your mining-related question here...")


# ------------------------------
# 🤖 CHAT LOGIC
# ------------------------------
if query:
    with st.spinner("🔍 Thinking with Phi-3-mini..."):
        raw_ans = st.session_state.rag.answer(query)
        cleaned = clean_text(raw_ans)
        formatted = format_answer_points(cleaned)

    st.session_state.chat_history.append((query, formatted))


# ------------------------------
# 💬 CHAT DISPLAY
# ------------------------------
for q, a in st.session_state.chat_history:
    st.markdown(f"<div class='user-bubble'>🧑‍💬 {q}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='bot-bubble'>🤖 {a}</div>", unsafe_allow_html=True)


# ------------------------------
# 🗑 CLEAR CHAT BUTTON
# ------------------------------
if st.button("🗑 Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()
