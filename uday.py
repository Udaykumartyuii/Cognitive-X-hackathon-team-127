import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from threading import Thread
from transformers import TextIteratorStreamer
import math

# --- Page Configuration ---
st.set_page_config(
    page_title="SmartCents – AI Financial Assistant",
    page_icon="💰",
    layout="wide"
)

# --- Custom UI Styling ---
custom_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    body {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background-color: #111827;
        color: #F9FAFB;
    }
    [data-testid="stSidebar"] {
        background-color: #1F2937;
        border-right: 1px solid #374151;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #F9FAFB;
    }
    .stButton > button {
        background-color: #4F46E5;
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        transition: background-color 0.3s ease;
    }
    .stButton > button:hover {
        background-color: #6366F1;
    }
    .stButton > button:focus {
        box-shadow: 0 0 0 3px #4f46e566;
        outline: none;
    }
    [data-testid="stChatInput"] {
        background-color: #1F2937;
    }
    [data-testid="stChatMessage"] {
        background-color: #374151;
        border-radius: 0.75rem;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        background-color: transparent;
        border-radius: 4px;
        padding-left: 10px;
        padding-right: 10px;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #374151;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: #374151;
        font-weight: bold;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# --- Model & Tokenizer Loading ---
@st.cache_resource
def load_model():
    model_path = "ibm-granite/granite-3.3-2b-instruct"
    if torch.cuda.is_available():
        device = "cuda"
        st.sidebar.success("🚀 GPU (CUDA) detected.", icon="✅")
    else:
        device = "cpu"
        st.sidebar.warning("⚠ No GPU detected.", icon="🐢")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map=device, load_in_8bit=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return model, tokenizer, device

# --- AI Response Generation (Streaming) ---
def generate_response(model, tokenizer, device, system_prompt, conversation, user_prompt, temperature, max_tokens):
    full_conversation = [{"role": "system", "content": system_prompt}, *conversation, {"role": "user", "content": user_prompt}]
    inputs = tokenizer.apply_chat_template(full_conversation, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = dict(inputs, streamer=streamer, max_new_tokens=max_tokens, do_sample=True, temperature=temperature, seed=42)
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()
    for new_text in streamer:
        yield new_text

# --- System Prompt Logic ---
def get_system_prompt(user_type):
    if user_type == "Student":
        return "You are 'SmartCents', a friendly AI financial assistant for students in India..."
    else:
        return "You are 'SmartCents', a professional AI financial advisor for working professionals in India..."

# --- Financial Calculator Functions ---
def calculate_emi(p, r, n):
    if p <= 0 or r <= 0 or n <= 0: return 0, 0, 0
    r_monthly = r / (12 * 100)
    n_months = n * 12
    emi = (p * r_monthly * (1 + r_monthly)*n_months) / ((1 + r_monthly)*n_months - 1)
    total_payment = emi * n_months
    total_interest = total_payment - p
    return emi, total_payment, total_interest

def calculate_sip(goal, years, rate):
    if goal <= 0 or years <= 0 or rate <= 0: return 0
    r_monthly = rate / (12 * 100)
    n_months = years * 12
    sip = goal * (r_monthly / (((1 + r_monthly)**n_months) - 1))
    return sip

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/684/684831.png", use_column_width=True)
    st.header("⚙ Controls & Settings")
    user_type = st.radio("Select Your Profile:", ("Professional", "Student"), help="SmartCents will adapt its tone based on your selection.")
    st.subheader("🤖 Model Parameters")
    temperature = st.slider("Temperature (Creativity)", 0.1, 1.0, 0.7, 0.05)
    max_tokens = st.slider("Max Response Length", 256, 2048, 1024, 64)
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.info("Disclaimer: SmartCents provides AI-based guidance and is not a substitute for certified financial advice.")

    st.markdown("---")
    st.markdown("<div style='text-align: center; color: #9CA3AF;'>Powered by SmartCents AI</div>", unsafe_allow_html=True)

# --- Main Content ---
st.title("💰 SmartCents – Your Personal AI Financial Assistant")
st.markdown("Your AI partner for **savings, taxes, investments, and financial planning in India.**")
st.divider()

with st.spinner("Initializing SmartCents AI..."):
    model, tokenizer, device = load_model()

tab1, tab2, tab3 = st.tabs(["🤖 AI Financial Chat", "🧮 Loan EMI Calculator", "🎯 Investment Goal Planner"])

# --- TAB 1: AI Financial Chat ---
with tab1:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    if prompt := st.chat_input("Ask SmartCents a finance question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            system_prompt = get_system_prompt(user_type)
            response_generator = generate_response(model, tokenizer, device, system_prompt, st.session_state.messages[:-1], prompt, temperature, max_tokens)
            full_response = st.write_stream(response_generator)
            st.session_state.messages.append({"role": "assistant", "content": full_response})

# --- TAB 2: Loan EMI Calculator ---
with tab2:
    st.header("Loan EMI Calculator")
    col1, col2 = st.columns(2)
    with col1:
        principal = st.number_input("Loan Amount (₹)", 1000, 100000000, 100000, 1000)
        rate = st.number_input("Annual Interest Rate (%)", 1.0, 25.0, 8.5, 0.1)
        tenure = st.number_input("Tenure (Years)", 1, 30, 5, 1)
    if st.button("Calculate EMI", use_container_width=True, type="primary"):
        emi, total_payment, total_interest = calculate_emi(principal, rate, tenure)
        with col2:
            st.metric("Your Monthly EMI (₹)", f"{emi:,.2f}")
            st.metric("Total Interest Payable (₹)", f"{total_interest:,.2f}")
            st.metric("Total Amount Payable (₹)", f"{total_payment:,.2f}")

# --- TAB 3: Investment Goal Planner ---
with tab3:
    st.header("Investment Goal Planner (SIP)")
    col1, col2 = st.columns(2)
    with col1:
        target_amount = st.number_input("Target Amount (₹)", 10000, 1000000000, 1000000, 10000)
        investment_period = st.number_input("Investment Period (Years)", 1, 50, 10, 1)
        expected_return = st.number_input("Expected Annual Return (%)", 1.0, 30.0, 12.0, 0.5)
    if st.button("Calculate Monthly SIP", use_container_width=True, type="primary"):
        monthly_sip = calculate_sip(target_amount, investment_period, expected_return)
        with col2:
            st.metric("Required Monthly SIP (₹)", f"{monthly_sip:,.2f}")
            st.success(f"You need to invest approx. *₹{monthly_sip:,.2f}* per month.")