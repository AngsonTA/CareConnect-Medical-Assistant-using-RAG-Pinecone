import time
import json
import streamlit as st
import warnings
from datetime import datetime
from rag import RAG

warnings.filterwarnings("ignore")

print("CareConnect Started.", flush=True)

# --------------------------------------------------
# Utility: Time-series query logger
# --------------------------------------------------
LOG_FILE = "query_log.json"

def log_query(query, response):
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "response": response
    }

    # Create log file if it doesn't exist
    try:
        with open(LOG_FILE, "r") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = []

    data.append(log_entry)

    with open(LOG_FILE, "w") as f:
        json.dump(data, f, indent=2)


# --------------------------------------------------
# Load RAG (Pinecone Vector DB)
# --------------------------------------------------
@st.cache_resource(show_spinner=True)
def load_rag():
    print("Loading Pinecone RAG...", flush=True)
    return RAG()

rag = load_rag()
print("RAG is ready!", flush=True)

# --------------------------------------------------
# JSON Data Ingestion
# --------------------------------------------------
if st.button("📥 Load Medical Data from JSON"):
    rag.upsert_from_json("medical_data.json")
    st.success("Medical data loaded from JSON successfully!")

# --------------------------------------------------
# Optional LLM (disabled by default)
# --------------------------------------------------
USE_LLM = False  # Enable only if you integrate a free LLM later

if USE_LLM:
    from model import LLM

    @st.cache_resource(show_spinner=True)
    def load_llm():
        return LLM(model_id="")  # placeholder

    llm = load_llm()

def get_response(query):
    """Get response using RAG (and optional LLM)."""
    context = rag.search(query)

    if USE_LLM:
        return llm.inference(
            prompt=f"Context:\n{context}\n\nQuestion:\n{query}"
        )

    return context


# --------------------------------------------------
# Streamlit UI
# --------------------------------------------------
st.set_page_config(page_title="CareConnect", layout="centered")

st.markdown(
    "<h1 style='text-align: center;'>🩺 CareConnect</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Your personal medical assistant powered by Pinecone RAG</p>",
    unsafe_allow_html=True
)

# --------------------------------------------------
# Chat Session State
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi, I'm CareConnect! How can I help you today?"
        }
    ]

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# User Input
# --------------------------------------------------
if prompt := st.chat_input("Ask a medical question"):
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    start = time.perf_counter()
    response = get_response(prompt)
    elapsed = time.perf_counter() - start
    print(f"Response time: {elapsed:.2f}s", flush=True)

    with st.chat_message("assistant"):
        st.markdown(response)

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

    # Log query as time-series data
    log_query(prompt, response)

# --------------------------------------------------
# Optional: View Time-series Logs
# --------------------------------------------------
if st.button("📊 View Query History (Time-Series)"):
    try:
        with open(LOG_FILE, "r") as f:
            st.json(json.load(f))
    except FileNotFoundError:
        st.info("No query history available yet.")
