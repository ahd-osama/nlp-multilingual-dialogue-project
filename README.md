# Multilingual Neural Dialogue Generation Across English & Arabic
**Course:** Natural Language Processing — Final Project (Option 2)  
**Institution:** Alexandria National University — Faculty of Computer and Data Science  

---

## Team Members & Student IDs
| Name | Student ID | University Email |
| :--- | :---: | :--- |
| **Ahd Osama** | `2305296` 
| **Amaal Hussein** | `2305280` 
| **Rana Waleed** | `2305288` 
| **Amira Mohammed** | `2305241` 
| **MennaTallah Ahmed** | `2305518`

---

## Executive Summary & What Was Done
This repository contains the complete implementation, training logs, evaluation metrics, and formal scientific report for our NLP Final Project. We developed an end-to-end **Multilingual Neural Dialogue Generation system** that maps conversational context to contextually relevant responses across two typologically distinct languages: **English** (an isolating, Germanic language) and **Modern Standard Arabic** (a morphologically rich, agglutinative Semitic language).

In strict compliance with **Option 2**, we implemented, trained, benchmarked, and compared **three distinct modeling paradigms**:
1. **Model 1 (Traditional Baseline):** A Bidirectional GRU Encoder coupled with a Bahdanau Additive Attention Decoder.
2. **Model 2 (Handcrafted Transformer):** A complete multi-head self-attention encoder-decoder network engineered **strictly from scratch** using pure PyTorch tensor operations (avoiding all forbidden modules such as `nn.Transformer` or `nn.MultiheadAttention`).
3. **Model 3 (Pretrained Multilingual Transfer):** Fine-tuning the `bigscience/mt0-small` checkpoint (300M parameters) using task prefixing and subword tokenization.

---

## Methodology & Technical Summary

### 1. Data Engineering & Preprocessing
* **Corpus Compilation:** We curated a balanced bilingual dataset of **6,000 clean conversational turns** (50% English from the *DialogSum* corpus, 50% Arabic from the *Alpaca Arabic Conversations* corpus), partitioned into an 85% train set (5,100 pairs) and a 15% test set (900 pairs).
* **Language-Specific Preprocessing:** 
  * English text underwent lowercasing, speaker tag stripping (`#Person1#:`), and regex punctuation isolation.
  * Arabic text underwent strict orthographic normalization (unification of Alef variants `أ, إ, آ` $\rightarrow$ `ا`, normalization of Yaa/Taa Marbuta `ى` $\rightarrow$ `ي`, `ة` $\rightarrow$ `ه`), alongside complete removal of non-semantic diacritics (*tashkeel*) and elongation (*tatweel*).
* **Tokenization Contrast:** Models 1 & 2 utilized a custom word-level vocabulary (12,000 max capacity, whitespace split), while Model 3 employed a native 250,000-token SentencePiece subword tokenizer.

### 2. Model Implementations
* **Model 1 (BiGRU + Attention):** Built with a 2-layer Bidirectional GRU encoder and additive Bahdanau attention scoring ($e_{ij} = v_a^\top \tanh(W_a s_{i-1} + U_a h_j)$) to capture temporal alignment dynamically. Trained with 50% Teacher Forcing and early stopping at Epoch 2.
* **Model 2 (From-Scratch Transformer):** Hand-coded from scratch featuring scaled dot-product attention ($\text{softmax}(\frac{QK^\top}{\sqrt{d_k}})V$) across 4 parallel heads, sinusoidal positional encodings, and a lower-triangular causal mask to prevent lookahead cheating during autoregressive decoding. 
* **Model 3 (Pretrained mT5/mT0):** Fine-tuned in full **FP32 precision** with AdamW ($\text{lr}=10^{-4}$) to resolve LayerNorm activation overflows (NaN loss) inherent in standard FP16 T5 training.

---

## Quantitative Benchmark Results
Evaluated on the independent test set of 900 conversational turns:

| Model Architecture | Val Loss ↓ | Perplexity ↓ | BLEU ↑ | ROUGE-L ↑ | Distinct-2 ↑ | Latency (ms) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1: GRU Seq2Seq** | 5.5620 | 260.34 | 9.51 | 9.77 | 38.52% | **9.38 ms** |
| **Model 2: Transformer (Scratch)** | 4.9319 | 138.65 | 11.96 | 9.36 | 12.07% | 33.24 ms |
| **Model 3: Pretrained mT5** | **2.5314** | **12.57** | **15.68** | **13.76** | **72.25%** | 382.63 ms |

### Per-Language Breakdown (English vs. Arabic BLEU):
* **English (EN):** Model 1 = `16.84` | Model 2 = `17.14` | Model 3 = `15.65`
* **Arabic (AR):** Model 1 = `0.00` | Model 2 = `0.00` | Model 3 = `13.71`

> **Scientific Discovery (The Arabic Morphology Barrier):** Models 1 and 2 scored 0.0 BLEU on Arabic because Arabic is highly agglutinative (cliticized prepositions and pronouns). A naive word-level tokenizer suffered extreme Out-Of-Vocabulary (OOV) rates, saturating outputs with `<unk>` tokens. Model 3 successfully bypassed this barrier using SentencePiece subword tokenization, achieving **13.71 BLEU** on Arabic.

---

