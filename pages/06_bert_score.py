"""BERT Score evaluation page."""

import streamlit as st
import sys
sys.path.append('/Users/mymac/Documents/applyjob/supportProjects/llm-evaluation-dashboard')

from modules.metrics.bert_score import calculate_bert_score, calculate_token_level_similarity, interpret_bert_score, get_bert_score_grade
from modules.visualizations.charts import create_heatmap, create_gauge_chart
from modules.visualizations.explanations import create_formula_expander
from modules.utils.examples import get_text_example_names, get_text_example

st.set_page_config(page_title="BERT Score", page_icon="🤖", layout="wide")

st.title("🤖 BERT Score Evaluation")

st.markdown("""
**Semantic Similarity via Embeddings** — Uses contextual embeddings to measure meaning similarity.
Best for: **Paraphrase Detection** and **Semantic Quality** assessment.
""")

# Input section
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Ground Truth (Reference)")
    example_name = st.selectbox("Choose example:", ["Custom"] + get_text_example_names(), key="bert_example")
    
    if example_name != "Custom":
        example = get_text_example(example_name)
        ground_truth = st.text_area("Reference text:", value=example.ground_truth, height=150, key="bert_ref")
        st.caption(f"Example: {example.description}")
    else:
        ground_truth = st.text_area("Reference text:", 
                                    value="The cat sat on the mat and looked outside.",
                                    height=150, key="bert_ref")

with col2:
    st.subheader("🤖 Model Prediction (Candidate)")
    if example_name != "Custom":
        prediction = st.text_area("Candidate text:", value=example.prediction, height=150, key="bert_cand")
    else:
        prediction = st.text_area("Candidate text:", 
                                  value="The cat was sitting on the mat and gazing outdoors.",
                                  height=150, key="bert_cand")

# Calculate button
if st.button("🧮 Calculate BERT Score", type="primary"):
    result = calculate_bert_score(ground_truth, prediction)
    
    st.divider()
    
    # Main score display
    col_gauge, col_info = st.columns([1, 2])
    
    with col_gauge:
        st.plotly_chart(create_gauge_chart(result['f1'], "BERT Score F1"), use_container_width=True)
    
    with col_info:
        st.subheader("📊 Semantic Similarity Analysis")
        
        f1 = result['f1']
        grade = get_bert_score_grade(f1)
        interpretation = interpret_bert_score(f1)
        
        st.markdown(f"**F1 Score:** {f1:.4f}")
        st.markdown(f"**Grade:** {grade}")
        st.markdown(f"**Quality:** {interpretation}")
        st.markdown(f"**Cosine Similarity:** {result['cosine_similarity']:.4f}")
        
        if not result.get('is_real_model', False):
            st.caption(result.get('note', ''))
    
    # Token-level analysis
    st.subheader("🔍 Token-Level Semantic Alignment")
    
    token_result = calculate_token_level_similarity(ground_truth, prediction)
    
    if token_result['ref_tokens'] and token_result['cand_tokens']:
        # Heatmap
        st.markdown("**Similarity Matrix (Token-to-Token):**")
        
        # Limit size for readability
        max_display = min(15, len(token_result['ref_tokens']), len(token_result['cand_tokens']))
        
        matrix_subset = [row[:max_display] for row in token_result['similarity_matrix'][:max_display]]
        ref_labels = token_result['ref_tokens'][:max_display]
        cand_labels = token_result['cand_tokens'][:max_display]
        
        fig = create_heatmap(matrix_subset, cand_labels, ref_labels, "Token Similarity Matrix")
        st.plotly_chart(fig, use_container_width=True)
        
        # Best matches
        st.markdown("**Best Token Matches:**")
        
        matches = token_result['matches']
        if matches:
            for match in matches[:10]:
                sim_pct = match['similarity'] * 100
                st.markdown(f"- **{match['ref_token']}** ↔ **{match['cand_token']}**: {sim_pct:.1f}% similar")
        else:
            st.warning("No significant token matches found (threshold: 30%)")
        
        # Precision/Recall breakdown
        st.subheader("📈 Precision vs Recall Breakdown")
        
        col_p, col_r = st.columns(2)
        with col_p:
            st.metric("Precision", f"{token_result['precision']:.4f}")
            st.caption("Avg best match from candidate → reference")
        with col_r:
            st.metric("Recall", f"{token_result['recall']:.4f}")
            st.caption("Avg best match from reference → candidate")
    
    # Comparison with lexical metrics
    st.subheader("🔄 Why BERT Score is Different")
    
    col_lex, col_sem = st.columns(2)
    
    with col_lex:
        st.markdown("**Lexical Metrics (BLEU/ROGUE):**")
        st.markdown("""
        - "sat" ≠ "was sitting" ❌
        - "looked" ≠ "gazing" ❌
        - "outside" ≠ "outdoors" ❌
        - **Score: Low** (different words)
        """)
    
    with col_sem:
        st.markdown("**BERT Score (Semantic):**")
        st.markdown("""
        - "sat" ≈ "was sitting" ✅
        - "looked" ≈ "gazing" ✅
        - "outside" ≈ "outdoors" ✅
        - **Score: High** (same meaning)
        """)

# Formula section
create_formula_expander('bert_score')

# Additional info
st.divider()
with st.expander("💡 BERT Score Advantages"):
    st.markdown("""
    **Why use BERT Score over BLEU/ROGUE?**
    
    | Scenario | BLEU/ROGUE | BERT Score |
    |----------|------------|------------|
    | "happy" vs "joyful" | Low | **High** ✅ |
    | "car" vs "automobile" | Low | **High** ✅ |
    | "run fast" vs "sprint" | Low | **High** ✅ |
    | Paraphrases | Low | **High** ✅ |
    | Word-for-word match | High | High |
    
    **How it works:**
    1. Convert each token to contextual embedding (768-dim vector)
    2. Calculate cosine similarity between all token pairs
    3. Greedy matching: each token matches to most similar counterpart
    4. Average similarities = Precision/Recall
    
    **Note:** This demo uses simplified embeddings. Real BERT Score uses pre-trained BERT.
    """)
