"""BLEU Score evaluation page."""

import streamlit as st
import sys
sys.path.append('/Users/mymac/Documents/applyjob/supportProjects/llm-evaluation-dashboard')

from modules.metrics.bleu import calculate_bleu, get_matching_ngrams_detailed, interpret_bleu_score
from modules.visualizations.charts import create_ngram_precision_chart, create_gauge_chart
from modules.visualizations.explanations import create_formula_expander
from modules.utils.examples import get_text_example_names, get_text_example
from modules.utils.text_processing import tokenize, get_ngrams

st.set_page_config(page_title="BLEU Score", page_icon="🔵", layout="wide")

st.title("🔵 BLEU Score Evaluation")

st.markdown("""
**Bilingual Evaluation Understudy** — Measures n-gram precision with brevity penalty.
Best for: **Machine Translation** evaluation.
""")

# Input section
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Ground Truth (Reference)")
    example_name = st.selectbox("Choose example:", ["Custom"] + get_text_example_names())
    
    if example_name != "Custom":
        example = get_text_example(example_name)
        ground_truth = st.text_area("Reference text:", value=example.ground_truth, height=100)
        st.caption(f"Example: {example.description}")
    else:
        ground_truth = st.text_area("Reference text:", 
                                    value="The cat sat on the mat and looked outside",
                                    height=100)

with col2:
    st.subheader("🤖 Model Prediction (Candidate)")
    if example_name != "Custom":
        prediction = st.text_area("Candidate text:", value=example.prediction, height=100)
    else:
        prediction = st.text_area("Candidate text:", 
                                  value="The cat sat on the mat",
                                  height=100)

# Calculate button
if st.button("🧮 Calculate BLEU Score", type="primary"):
    result = calculate_bleu(ground_truth, prediction)
    
    # Display main score
    st.divider()
    
    score_col, interp_col = st.columns([1, 2])
    
    with score_col:
        st.plotly_chart(create_gauge_chart(result['bleu'], "BLEU Score"), use_container_width=True)
    
    with interp_col:
        st.subheader("📊 Score Interpretation")
        st.markdown(f"**Score: {result['bleu']:.4f}**")
        st.markdown(f"**Quality: {interpret_bleu_score(result['bleu'])}**")
        
        # Components
        st.markdown(f"- **Brevity Penalty:** {result['brevity_penalty']:.4f}")
        st.markdown(f"- **Geo-Mean Precision:** {result['geo_mean_precision']:.4f}")
        st.markdown(f"- **Reference Length:** {result['ref_length']} tokens")
        st.markdown(f"- **Candidate Length:** {result['cand_length']} tokens")
    
    # N-gram precision breakdown
    st.subheader("📈 N-gram Precision Breakdown")
    
    chart_col, detail_col = st.columns([2, 1])
    
    with chart_col:
        fig = create_ngram_precision_chart(
            result['precisions'],
            result['clipped_counts'],
            result['total_counts']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with detail_col:
        st.markdown("**Precision Details:**")
        for i, (p, clipped, total) in enumerate(zip(
            result['precisions'], 
            result['clipped_counts'], 
            result['total_counts']
        ), 1):
            st.markdown(f"**{i}-gram:** {p:.4f}")
            st.caption(f"Matches: {clipped}/{total}")
    
    # Detailed matching
    st.subheader("🔍 Detailed N-gram Matching")
    
    tab1, tab2, tab3, tab4 = st.tabs(["1-gram", "2-gram", "3-gram", "4-gram"])
    
    tabs = [tab1, tab2, tab3, tab4]
    for n, tab in enumerate(tabs, 1):
        with tab:
            details = get_matching_ngrams_detailed(ground_truth, prediction, n)
            
            col_a, col_b = st.columns(2)
            
            with col_a:
                st.markdown(f"**{n}-grams in Reference:**")
                for gram in details['ref_ngrams'][:10]:
                    st.markdown(f"- {' '.join(gram)}")
                if len(details['ref_ngrams']) > 10:
                    st.caption(f"... and {len(details['ref_ngrams']) - 10} more")
            
            with col_b:
                st.markdown(f"**Matched {n}-grams:**")
                for match in details['matches'][:10]:
                    st.markdown(f"- {' '.join(match['ngram'])} " +
                              f"(ref: {match['reference_count']}, cand: {match['candidate_count']})")
                
                if details['over_matches']:
                    st.markdown("**Over-generated:**")
                    for over in details['over_matches'][:5]:
                        st.markdown(f"- {' '.join(over['ngram'])} " +
                                  f"(excess: {over['excess']})")

# Formula section
create_formula_expander('bleu')

# Additional info
st.divider()
with st.expander("💡 Understanding BLEU Score"):
    st.markdown("""
    **Why BLEU works for translation:**
    1. **N-gram precision** ensures word choice accuracy
    2. **Brevity penalty** prevents overly short outputs
    3. **Multiple n-gram sizes** capture fluency (1-gram = content, 4-gram = fluency)
    
    **Limitations:**
    - Doesn't capture semantic meaning (synonyms score low)
    - Sensitive to word order changes
    - Requires reference text
    """)
