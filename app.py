"""LLM Evaluation Metrics Dashboard

A comprehensive educational dashboard demonstrating 5 key NLP evaluation metrics:
- BLEU Score (n-gram precision with brevity penalty)
- ROGUE Score (recall-oriented with 5 variants)
- Perplexity (model confidence measurement)
- Mean Reciprocal Rank (ranking evaluation)
- BERT Score (semantic similarity via embeddings)
"""

import streamlit as st

st.set_page_config(
    page_title="LLM Evaluation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 LLM Evaluation Metrics Dashboard")

st.markdown("""
## Welcome!

This dashboard provides **interactive visualizations** of 5 essential NLP evaluation metrics
covering both **lexical overlap** (BLEU, ROGUE) and **semantic similarity** (BERT Score) approaches,
along with **model confidence** (Perplexity) and **ranking quality** (MRR) metrics.

### 📚 What You'll Learn

| Metric | Focus | Use Case |
|--------|-------|----------|
| **BLEU Score** | N-gram precision | Machine translation evaluation |
| **ROGUE Score** | N-gram recall | Text summarization evaluation |
| **Perplexity** | Token probability | Language model confidence |
| **MRR** | Ranking position | Question-answering / retrieval |
| **BERT Score** | Semantic similarity | Paraphrase detection |

### 🎯 Getting Started

Use the **sidebar navigation** to explore each metric:
- **Overview**: Compare all metrics side-by-side
- **Individual Pages**: Deep dive into each metric with step-by-step calculations

### 💡 Key Concepts

**Ground Truth vs Prediction**: Most metrics compare a *reference* (ground truth) text
against a *candidate* (model prediction) to measure quality.

**Precision vs Recall**: 
- **Precision** (BLEU): Of the words generated, how many are correct?
- **Recall** (ROGUE): Of the correct words, how many were generated?

---

*Built with ❤️ using Streamlit, NLTK, and Transformers*
""")

st.sidebar.success("Select a page above to explore metrics!")
