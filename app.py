# app.py — Streamlit Chatbot (LoRA Fine-tuned) — FIXED for Q&A single-turn
# Run: streamlit run app.py

import os
import json
import time
import re
from typing import List, Dict, Optional, Tuple

import torch
import streamlit as st
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# =========================
# PAGE
# =========================
st.set_page_config(page_title="Q&A Chatbot (LoRA)", page_icon="🤖", layout="centered")

# =========================
# DEVICE
# =========================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# =========================
# DEFAULT PATHS
# =========================
DEFAULT_ADAPTER_DIR = os.getenv("ADAPTER_PATH", "outputs_lora")
DEFAULT_DATASET_CSV = os.getenv("DATASET_CSV", "Dataset_Q&A.csv")


# =========================
# PROMPT FORMAT (HARUS SAMA DENGAN NOTEBOOK)
# =========================
def format_input(instruction: str, user_input: str) -> str:
    instruction = (instruction or "").strip()
    user_input = (user_input or "").strip()

    if user_input:
        return (
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Input:\n"
            f"{user_input}\n\n"
            "### Response:\n"
        )
    else:
        return (
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Response:\n"
        )


def extract_response(decoded_text: str, prompt_text: str) -> str:
    # Ambil bagian setelah marker Response
    if "### Response:" in decoded_text:
        return decoded_text.split("### Response:", 1)[-1].strip()

    # fallback: jika prompt ikut ter-decode
    if decoded_text.startswith(prompt_text):
        return decoded_text[len(prompt_text):].strip()

    return decoded_text.strip()


def build_history_text(messages: List[Dict[str, str]], max_turns: int = 3) -> str:
    """
    Optional: gabungkan beberapa turn terakhir.
    WARNING: untuk model Q&A single-turn, ini bisa bikin output makin ngawur
             kalau jawaban sebelumnya sudah salah.
    """
    # ambil terakhir 2*max_turns pesan (user+assistant)
    msgs = messages[-2 * max_turns :]
    lines = []
    for m in msgs:
        if m["role"] == "user":
            lines.append(f"User: {m['content']}")
        else:
            lines.append(f"Assistant: {m['content']}")
    return "\n".join(lines).strip()


# =========================
# READ ADAPTER CONFIG: cari base model yang benar
# =========================
def read_base_model_from_adapter(adapter_dir: str) -> Optional[str]:
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    if not os.path.exists(cfg_path):
        return None
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return cfg.get("base_model_name_or_path")
    except Exception:
        return None


# =========================
# (OPTIONAL) LOAD CSV FOR TESTING
# =========================
def _norm_col(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(c).strip().lower())

def read_csv_robust(path: str) -> pd.DataFrame:
    attempts = [
        {"encoding": "utf-8",     "sep": ","},
        {"encoding": "utf-8-sig", "sep": ","},
        {"encoding": "cp1252",    "sep": ","},
        {"encoding": "latin-1",   "sep": ","},
        {"encoding": "cp1252",    "sep": ";"},
        {"encoding": "latin-1",   "sep": ";"},
    ]
    last_err = None
    for a in attempts:
        try:
            df = pd.read_csv(path, **a)
            if df.shape[1] == 1:
                continue
            return df
        except Exception as e:
            last_err = e
    # fallback replace
    df = pd.read_csv(path, encoding="cp1252", sep=",", encoding_errors="replace")
    if df.shape[1] == 1:
        df = pd.read_csv(path, encoding="cp1252", sep=";", encoding_errors="replace")
    return df

def detect_qa_columns(df: pd.DataFrame) -> Tuple[str, str]:
    col_map = {_norm_col(c): c for c in df.columns}
    if all(k in col_map for k in ["instruction", "input", "output"]):
        return col_map["input"], col_map["output"]

    q_candidates = ["question", "pertanyaan", "q", "ask", "prompt", "input"]
    a_candidates = ["answer", "jawaban", "a", "response", "output"]

    def find_first(cands):
        for k in cands:
            nk = _norm_col(k)
            for normed, orig in col_map.items():
                if nk == normed or nk in normed:
                    return orig
        return None

    q_col = find_first(q_candidates)
    a_col = find_first(a_candidates)
    if q_col is None or a_col is None:
        raise ValueError(f"Kolom Q&A tidak terdeteksi. Kolom: {list(df.columns)}")
    return q_col, a_col

@st.cache_data(show_spinner=False)
def load_dataset_csv(csv_path: str) -> Optional[pd.DataFrame]:
    if not csv_path or not os.path.exists(csv_path):
        return None
    return read_csv_robust(csv_path)


# =========================
# LOAD MODEL (CACHE)
# =========================
@st.cache_resource(show_spinner=True)
def load_tokenizer_and_model(base_model: str, adapter_dir: str, use_lora: bool):
    # tokenizer (prefer adapter)
    try:
        tok = AutoTokenizer.from_pretrained(adapter_dir, use_fast=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(base_model, use_fast=True)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    use_cuda = (DEVICE.type == "cuda")
    dtype = torch.float16 if use_cuda else torch.float32

    # Load base
    if use_cuda:
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=dtype,
            device_map={"": 0},  # paksa GPU0
            low_cpu_mem_usage=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=dtype,
            device_map=None,
            low_cpu_mem_usage=True,
        ).to("cpu")

    # Attach LoRA (optional toggle)
    if use_lora:
        model = PeftModel.from_pretrained(base, adapter_dir)
    else:
        model = base

    model.eval()
    return tok, model


# =========================
# UI
# =========================
st.title("🤖 Q&A Chatbot (LoRA Fine-tuned)")
st.caption("FIX: base model cocok dengan adapter + prompt single-turn (pertanyaan terakhir) agar tidak ngelantur.")

with st.sidebar:
    st.header("Settings")

    adapter_dir = st.text_input("Adapter (LoRA) folder", value=DEFAULT_ADAPTER_DIR)

    # baca base model yang benar dari adapter_config.json
    detected_base = read_base_model_from_adapter(adapter_dir)
    if detected_base:
        st.write("Base model (detected):")
        st.code(detected_base)
        base_model = st.text_input("Base model (harus sama dengan detected)", value=detected_base)
    else:
        base_model = st.text_input("Base model", value="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        st.warning("Tidak menemukan adapter_config.json, pastikan folder adapter benar.")

    use_lora = st.checkbox("Use LoRA adapter", value=True)
    use_history_prompt = st.checkbox("Use history in prompt (opsional)", value=False)
    history_turns = st.slider("History turns (if enabled)", 1, 6, 3)

    st.divider()

    instruction = st.text_area(
        "System instruction",
        value="Jawab pertanyaan pengguna berikut dengan jelas, sopan, dan akurat terkait informasi Mirota Kampus.",
        height=90,
    )

    max_input_tokens = st.slider("Max input tokens (truncate)", 128, 2048, 512, step=64)
    max_new_tokens = st.slider("Max new tokens", 16, 512, 128, step=16)

    # DEFAULT aman: deterministic
    deterministic = st.checkbox("Deterministic (recommended)", value=True)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.2, step=0.05)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.9, step=0.05)

    repetition_penalty = st.slider("Repetition penalty", 1.0, 1.3, 1.1, step=0.05)

    st.divider()
    st.write("Device:", f"`{DEVICE}`")
    if DEVICE.type != "cuda":
        st.warning("GPU tidak terdeteksi. Jika Anda butuh GPU, pastikan PyTorch CUDA terpasang dan run di mesin GPU.")

    load_btn = st.button("Reload model", use_container_width=True)
    clear_btn = st.button("Clear chat", use_container_width=True)

    st.divider()
    st.subheader("Dataset CSV (opsional untuk testing)")
    dataset_csv_path = st.text_input("Path CSV", value=DEFAULT_DATASET_CSV)
    show_ground_truth = st.checkbox("Tampilkan jawaban referensi", value=False)


if load_btn:
    load_tokenizer_and_model.clear()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_input" not in st.session_state:
    st.session_state.pending_input = ""

if clear_btn:
    st.session_state.messages = []
    st.session_state.pending_input = ""


# =========================
# Dataset sample picker (optional)
# =========================
df_csv = load_dataset_csv(dataset_csv_path)
with st.expander("📄 Dataset CSV Samples (opsional)"):
    if df_csv is None:
        st.info("CSV tidak ditemukan / tidak di-load. (Opsional)")
    else:
        st.write(f"Loaded: **{dataset_csv_path}** | rows={len(df_csv)}")
        try:
            q_col, a_col = detect_qa_columns(df_csv)
            st.success(f"Detected Q&A columns -> Q: `{q_col}` | A: `{a_col}`")

            idx = st.number_input("Index sample", 0, max(0, len(df_csv) - 1), 0, 1)
            q_text = str(df_csv.loc[int(idx), q_col])

            st.text_area("Pertanyaan (Q)", value=q_text, height=120)

            if show_ground_truth:
                a_text = str(df_csv.loc[int(idx), a_col])
                st.text_area("Jawaban Referensi (A)", value=a_text, height=160)

            if st.button("Gunakan Q ini sebagai input chat", use_container_width=True):
                st.session_state.pending_input = q_text

        except Exception as e:
            st.error(f"Gagal deteksi kolom Q&A: {e}")


# =========================
# LOAD MODEL
# =========================
if detected_base and base_model.strip() != detected_base.strip():
    st.error(
        "Base model Anda TIDAK sama dengan base model saat adapter dilatih.\n"
        "Ini penyebab utama output ngelantur.\n"
        "Samakan base_model dengan yang detected."
    )
    st.stop()

try:
    tokenizer, model = load_tokenizer_and_model(base_model, adapter_dir, use_lora)
except Exception as e:
    st.error(
        "Gagal load model/adapter. Pastikan:\n"
        "- Folder adapter benar dan berisi adapter_config.json + adapter_model.*\n"
        "- Base model benar\n"
        f"\nDetail error: {e}"
    )
    st.stop()


# =========================
# Render Chat History (UI multi-turn tetap)
# =========================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


# =========================
# Chat input
# =========================
user_text = st.chat_input("Tulis pertanyaan Anda...")
if not user_text and st.session_state.pending_input:
    user_text = st.session_state.pending_input
    st.session_state.pending_input = ""

if user_text:
    # show user message
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.write(user_text)

    # =========================
    # IMPORTANT FIX:
    # - Default: prompt hanya pertanyaan terakhir (sesuai training Q&A single-turn)
    # - Optional: include history (hati-hati)
    # =========================
    if use_history_prompt:
        hist = build_history_text(st.session_state.messages[:-1], max_turns=int(history_turns))
        model_input = f"{hist}\nUser: {user_text}".strip()
    else:
        model_input = user_text.strip()

    prompt = format_input(instruction, model_input)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=int(max_input_tokens),
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.write("Generating...")

        t0 = time.time()
        with torch.no_grad():
            gen_kwargs = dict(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                repetition_penalty=float(repetition_penalty),
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

            # deterministic = recommended for Q&A
            if deterministic or temperature <= 0.0:
                gen_kwargs.update(dict(do_sample=False))
            else:
                gen_kwargs.update(dict(
                    do_sample=True,
                    temperature=float(temperature),
                    top_p=float(top_p),
                ))

            gen_ids = model.generate(**gen_kwargs)

        dt = time.time() - t0

        decoded = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
        answer = extract_response(decoded, prompt)

        placeholder.write(answer)
        st.caption(f"Done in {dt:.2f}s | device={DEVICE} | lora={use_lora} | history_prompt={use_history_prompt}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
