"""ROGUE Score evaluation page."""

import streamlit as st
import sys
sys.path.append('/Users/mymac/Documents/applyjob/supportProjects/llm-evaluation-dashboard')

from modules.metrics.rogue import calculate_all_rogue, calculate_rogue_l, interpret_rogue_score
from modules.visualizations.charts import create_bar_chart, create_gauge_chart
from modules.visualizations.explanations import create_formula_expander
from modules.utils.examples import get_text_example_names, get_text_example

st.set_page_config(page_title="ROGUE Score", page_icon="🔴", layout="wide")

st.title("🔴 ROGUE Score Evaluation")

st.markdown("""
**Recall-Oriented Understudy for Gisting Evaluation** — Focuses on recall, not precision.
Best for: **Text Summarization** evaluation.
""")

# Variant selector
variant = st.selectbox(
    "Select ROGUE Variant:",
    ["All Variants", "ROGUE-1 (Unigram)", "ROGUE-2 (Bigram)", "ROGUE-L (LCS)", 
     "ROGUE-S (Skip-bigram)", "ROGUE-SU (Skip + Unigram)", "ROGUE-W (Weighted LCS)"]
)

# Input section
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Ground Truth (Reference)")
    example_name = st.selectbox("Choose example:", ["Custom"] + get_text_example_names(), key="rogue_example")
    
    if example_name != "Custom":
        example = get_text_example(example_name)
        ground_truth = st.text_area("Reference text:", value=example.ground_truth, height=150, key="rogue_ref")
        st.caption(f"Example: {example.description}")
    else:
        ground_truth = st.text_area("Reference text:", 
                                    value="The cat sat on the mat and looked outside at the birds.",
                                    height=150, key="rogue_ref")

with col2:
    st.subheader("🤖 Model Prediction (Candidate)")
    if example_name != "Custom":
        prediction = st.text_area("Candidate text:", value=example.prediction, height=150, key="rogue_cand")
    else:
        prediction = st.text_area("Candidate text:", 
                                  value="The cat sat on the mat and looked outside.",
                                  height=150, key="rogue_cand")

# Calculate button
if st.button("🧮 Calculate ROGUE Score", type="primary"):
    results = calculate_all_rogue(ground_truth, prediction)
    
    st.divider()
    
    # Display based on selected variant
    if variant == "All Variants":
        st.subheader("📊 All ROGUE Variants Comparison")
        
        # Create comparison data
        comparison_data = {
            "ROGUE-1": results['rogue1']['f1'],
            "ROGUE-2": results['rogue2']['f1'],
            "ROGUE-L": results['rogueL']['f1'],
            "ROGUE-S": results['rogueS']['f1'],
            "ROGUE-SU": results['rogueSU']['f1'],
            "ROGUE-W": results['rogueW']['f1']
        }
        
        col_chart, col_table = st.columns([2, 1])
        
        with col_chart:
            fig = create_bar_chart(comparison_data, "ROGUE F1 Scores Comparison")
            st.plotly_chart(fig, use_container_width=True)
        
        with col_table:
            st.markdown("**F1 Scores:**")
            for name, score in comparison_data.items():
                st.markdown(f"**{name}:** {score:.4f}")
            
            st.markdown("---")
            st.caption("ROGUE-N: N-gram recall")
            st.caption("ROGUE-L: LCS-based (word order)")
            st.caption("ROGUE-S: Skip-bigrams")
            st.caption("ROGUE-SU: S + Unigrams")
            st.caption("ROGUE-W: Weighted consecutive matches")
    
    else:
        # Display single variant
        variant_map = {
            "ROGUE-1 (Unigram)": ('rogue1', results['rogue1']),
            "ROGUE-2 (Bigram)": ('rogue2', results['rogue2']),
            "ROGUE-L (LCS)": ('rogueL', results['rogueL']),
            "ROGUE-S (Skip-bigram)": ('rogueS', results['rogueS']),
            "ROGUE-SU (Skip + Unigram)": ('rogueSU', results['rogueSU']),
            "ROGUE-W (Weighted LCS)": ('rogueW', results['rogueW'])
        }
        
        key, result = variant_map[variant]
        
        col_gauge, col_details = st.columns([1, 2])
        
        with col_gauge:
            st.plotly_chart(create_gauge_chart(result['f1'], f"{variant} F1"), use_container_width=True)
        
        with col_details:
            st.subheader(f"📊 {variant} Details")
            st.markdown(f"**F1 Score:** {result['f1']:.4f}")
            st.markdown(f"**Quality:** {interpret_rogue_score(result['f1'])}")
            st.markdown(f"- **Precision:** {result['precision']:.4f}")
            st.markdown(f"- **Recall:** {result['recall']:.4f}")
            
            # Variant-specific details
            if key == 'rogueL' and 'lcs' in result:
                st.markdown(f"- **LCS Length:** {result['lcs_length']} tokens")
                st.markdown(f"- **LCS:** {' '.join(result['lcs'][:10])}")
            elif key in ['rogue1', 'rogue2', 'rogueS'] and 'matches' in result:
                st.markdown(f"- **Matches:** {result['matches']} n-grams")
    
    # ROGUE-L LCS Visualization (special case)
    if variant in ["All Variants", "ROGUE-L (LCS)"]:
        st.subheader("🔍 ROGUE-L: Longest Common Subsequence Visualization")
        
        rogue_l = results['rogueL']
        
        if 'lcs' in rogue_l and rogue_l['lcs']:
            st.markdown("**LCS (Longest Common Subsequence):**")
            st.markdown(f"### {' → '.join(rogue_l['lcs'])}")
            
            st.caption(f"""
            This sequence appears in both texts in the same order (but not necessarily consecutively).
            Length: {rogue_l['lcs_length']} tokens out of {rogue_l['ref_length']} reference tokens.
            Recall = {rogue_l['lcs_length']}/{rogue_l['ref_length']} = {rogue_l['recall']:.4f}
            """)
            
            # Visual alignment
            st.markdown("**Visual Alignment:**")
            
            ref_tokens = ground_truth.split()
            cand_tokens = prediction.split()
            lcs_tokens = rogue_l['lcs']
            
            # Mark matching tokens
            ref_highlighted = []
            cand_highlighted = []
            
            lcs_idx = 0
            for token in ref_tokens:
                if lcs_idx < len(lcs_tokens) and token.lower() == lcs_tokens[lcs_idx].lower():
                    ref_highlighted.append(f"**{token}**")
                    lcs_idx += 1
                else:
                    ref_highlighted.append(token)
            
            lcs_idx = 0
            for token in cand_tokens:
                if lcs_idx < len(lcs_tokens) and token.lower() == lcs_tokens[lcs_idx].lower():
                    cand_highlighted.append(f"**{token}**")
                    lcs_idx += 1
                else:
                    cand_highlighted.append(token)
            
            col_ref, col_cand = st.columns(2)
            with col_ref:
                st.markdown("**Reference:**")
                st.markdown(" ".join(ref_highlighted))
            with col_cand:
                st.markdown("**Candidate:**")
                st.markdown(" ".join(cand_highlighted))
            
            st.caption("**Bold** = part of LCS")

# Formula section
create_formula_expander('rogue')

# Additional info
st.divider()
with st.expander("💡 Understanding ROGUE vs BLEU"):
    st.markdown("""
    | Aspect | BLEU | ROGUE |
    |--------|------|-------|
    | **Focus** | Precision | Recall |
    | **Penalizes** | Over-generation | Under-generation |
    | **Best for** | Translation | Summarization |
    | **N-grams** | Multiple (1-4) | Usually 1-2 |
    | **Word Order** | Strict | Flexible (ROGUE-L) |
    
    **When to use ROGUE:**
    - Summarization: You want to ensure all key points are covered (recall)
    - Allow some flexibility in phrasing
    - Don't want to penalize synonyms heavily
    """)
