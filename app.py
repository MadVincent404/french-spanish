import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from pathlib import Path
import time

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = Path("./mon_modele_espagnol_propre")
MAX_INPUT_TOKENS = 256
MAX_NEW_TOKENS   = 256

st.set_page_config(
    page_title="FR → ES · NLLB Fine-tuned",
    layout="centered",
)

# ── CSS minimal ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { max-width: 780px; padding-top: 2rem; }
    .metric-row { display: flex; gap: 1.5rem; margin-bottom: 1rem; }
    .metric-box {
        flex: 1; background: #f8f9fa; border: 1px solid #e9ecef;
        border-radius: 8px; padding: 0.75rem 1rem;
        font-size: 0.82rem; color: #495057;
    }
    .metric-box span { display: block; font-size: 1.1rem; font-weight: 600; color: #212529; }
    .result-box {
        background: #f1f8f1; border: 1px solid #c3e6cb;
        border-radius: 8px; padding: 1rem 1.25rem;
        font-size: 1.05rem; line-height: 1.6; color: #155724;
        min-height: 60px;
    }
    .latency { font-size: 0.78rem; color: #868e96; margin-top: 0.4rem; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load model (cached) ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Chargement du modèle…")
def load_model():
    if not MODEL_PATH.exists():
        return None, None

    # Tokenizer — cherche d'abord dans le dossier propre, sinon fallback
    tokenizer_path = MODEL_PATH
    if not (MODEL_PATH / "tokenizer.json").exists():
        fallback = MODEL_PATH.parent / "mon_modele_espagnol"
        if fallback.exists():
            tokenizer_path = fallback

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    device    = "cuda" if torch.cuda.is_available() else "cpu"

    # Détecte si c'est un modèle PEFT ou un modèle mergé
    adapter_config = MODEL_PATH / "adapter_config.json"
    if adapter_config.exists():
        # Modèle PEFT — charge via PeftModel
        from peft import PeftModel
        base_name = "facebook/nllb-200-distilled-600M"
        base = AutoModelForSeq2SeqLM.from_pretrained(
            base_name,
            dtype=torch.float16 if device == "cuda" else torch.float32,
        )
        model = PeftModel.from_pretrained(base, str(MODEL_PATH))
        model = model.merge_and_unload()
    else:
        # Modèle mergé directement utilisable
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(MODEL_PATH),
            dtype=torch.float16 if device == "cuda" else torch.float32,
        )

    model = model.to(device)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("Traduction Français → Espagnol")
st.caption("NLLB-200 · Fine-tuné avec QLoRA sur 4,9M de paires EUBookshop")

st.markdown("""
<div class="metric-row">
  <div class="metric-box">BLEU Score<span>79.53</span></div>
  <div class="metric-box">BERTScore F1<span>0.9656</span></div>
  <div class="metric-box">COMET Score<span>0.8992</span></div>
  <div class="metric-box">Dataset<span>4,9M paires</span></div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Model check ───────────────────────────────────────────────────────────────
if model is None:
    st.error(
        f"Modèle introuvable dans `{MODEL_PATH}`.\n\n"
        "Placez le dossier `mon_modele_espagnol/` à la racine du projet."
    )
    st.stop()

device = next(model.parameters()).device

# ── Input ─────────────────────────────────────────────────────────────────────
text_input = st.text_area(
    "Texte en français",
    placeholder="Ex : La Commission européenne propose de nouvelles mesures…",
    height=140,
    max_chars=1000,
    label_visibility="collapsed",
)

col_btn, col_clear = st.columns([2, 1])
with col_btn:
    translate_btn = st.button("Traduire →", type="primary", use_container_width=True)
with col_clear:
    clear_btn = st.button("Effacer", use_container_width=True)

if clear_btn:
    st.rerun()

# ── Translation ───────────────────────────────────────────────────────────────
if translate_btn and text_input.strip():
    with st.spinner("Traduction en cours…"):
        tokenizer.src_lang = "fra_Latn"
        tokenizer.tgt_lang = "spa_Latn"

        inputs = tokenizer(
            text_input.strip(),
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        ).to(device)

        forced_bos = tokenizer.convert_tokens_to_ids("spa_Latn")

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=4,
                early_stopping=True,
            )
        latency_ms = (time.perf_counter() - t0) * 1000

        translation = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    st.markdown("**Traduction**")
    st.markdown(f'<div class="result-box">{translation}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="latency">⏱ {latency_ms:.0f} ms · '
        f'{"GPU " + str(device).upper() if device.type == "cuda" else "CPU"} · '
        f'{len(text_input.split())} mots en entrée</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Détails techniques"):
        st.json({
            "source_lang":    "fra_Latn",
            "target_lang":    "spa_Latn",
            "input_tokens":   inputs["input_ids"].shape[1],
            "output_tokens":  output_ids.shape[1],
            "latency_ms":     round(latency_ms, 1),
            "device":         str(device),
            "beam_size":      4,
        })

elif translate_btn and not text_input.strip():
    st.warning("Entrez un texte à traduire.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Modèle : NLLB-200 · Fine-tuning QLoRA (LoRA r=16, α=32) · "
    "Entraîné sur Kaggle (Tesla P100 16GB) · 4h15 d'entraînement"
)