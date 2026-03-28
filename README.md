# FR → ES Neural Translator

Fine-tuning de **NLLB-200** (Meta) avec **QLoRA / PEFT** pour la traduction Français → Espagnol.  
Entraîné sur 4,9M de paires de phrases parallèles du corpus **EUBookshop (OPUS)**.

---

## Résultats

| Métrique | Score |
|---|---|
| BLEU | **79.53** |
| BERTScore F1 | **0.9656** |
| COMET | **0.8992** |

> Entraînement : 4h15 sur Kaggle (NVIDIA Tesla P100 · 16GB VRAM)

---

## Structure

```
.
├── app.py                   # Interface Streamlit
├── requirements.txt
├── mon_modele_espagnol/     # Poids du modèle fine-tuné (non versionné)
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors
│   ├── sentencepiece.bpe.model
│   ├── special_tokens_map.json
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── notebooks/
    ├── lora-nllb.ipynb      # Entraînement
    └── nllb-lora-metrics.ipynb  # Évaluation
```

---

## Installation

**Prérequis :** Python 3.11.9

```bash
git clone https://github.com/<votre-repo>/fr-es-translator
cd fr-es-translator

pip install -r requirements.txt
```

Placez le dossier `mon_modele_espagnol/` à la racine du projet.

---

## Lancement

```bash
streamlit run app.py
```

L'interface est accessible sur `http://localhost:8501`.

> **GPU** : si CUDA est disponible, le modèle est chargé automatiquement en `float16`.  
> **CPU** : fonctionne en `float32`, latence plus élevée (~10-30s selon la machine).

---

## Méthode

| Paramètre | Valeur |
|---|---|
| Modèle de base | `facebook/nllb-200-distilled-600M` |
| Technique | QLoRA (LoRA + quantification 4-bit) |
| Dataset | EUBookshop FR↔ES — 4 937 007 paires |
| GPU | NVIDIA Tesla P100 16GB (Kaggle) |
| Durée entraînement | 4h 15min |
| Train loss | 2.0768 |

---

## Référence

```bibtex
@misc{hu2021lora,
  title   = {LoRA: Low-Rank Adaptation of Large Language Models},
  author  = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and
             Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and
             Wang, Lu and Chen, Weizhu},
  year    = {2021},
  eprint  = {2106.09685},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```
