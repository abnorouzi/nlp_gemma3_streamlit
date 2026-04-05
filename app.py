import streamlit as st
from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# ---------- Page Config ----------
st.set_page_config(
    page_title="Local Persian Chatbot",
    page_icon="🤖",
    layout="wide"
)

# ---------- Model Info ----------
st.markdown("""
# 🤖 Gemma-3-4B Persian Chatbot
> یک چت‌بات فارسی هوشمند با قابلیت حافظه کوتاه‌مدت و تنظیمات پیشرفته.
""")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ تنظیمات")

    max_tokens = st.slider("Max Tokens", 100, 1000, 500)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7)
    history_length = st.slider("History Length (messages)", 2, 20, 10)

    if st.button("🗑️ پاک کردن چت"):
        st.session_state.messages = []
        st.rerun()

# ---------- Load Model ----------
@st.cache_resource
def load_model():
    return ChatLlamaCpp(
        model_path="gemma-3-4b-persian-v0.Q4_K_M.gguf",
        n_gpu_layers=0,
        max_tokens=max_tokens,
        temperature=temperature,
        n_ctx=2048,
        verbose=False,
        streaming=True
    )

llm = load_model()

# ---------- Session State ----------
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="تو یک دستیار فارسی حرفه‌ای هستی و دقیق و مفید پاسخ می‌دهی.")
    ]

# ---------- Display Chat ----------
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# ---------- User Input ----------
user_input = st.chat_input("پیام خود را بنویس...")

if user_input:
    # نمایش پیام کاربر
    with st.chat_message("user"):
        st.markdown(user_input)

    st.session_state.messages.append(HumanMessage(content=user_input))

    # محدود کردن history
    st.session_state.messages = st.session_state.messages[-history_length:]

    # نمایش پاسخ مدل (streaming)
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        for chunk in llm.stream(st.session_state.messages):
            full_response += chunk.content
            response_placeholder.markdown(full_response + "▌")  # نشانگر در حال تایپ

        response_placeholder.markdown(full_response)

    st.session_state.messages.append(AIMessage(content=full_response))
