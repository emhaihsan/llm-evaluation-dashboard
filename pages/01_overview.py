"""Overview page - Compare all metrics."""

import streamlit as st
import sys
sys.path.append('/Users/mymac/Documents/applyjob/supportProjects/llm-evaluation-dashboard')

from modules.metrics.bleu import calculate_bleu, interpret_bleu_score
from modules.metrics.rogue import calculate_all_rogue, interpret_rogue_score
from modules.metrics.perplexity import calculate_perplexity_approximation, interpret_perplexity
from modules.metrics.bert_score import calculate_bert_score, interpret_bert_score
from modules.visualizations.charts import create_radar_chart, create_bar_chart
from modules.visualizations.explanations import show_metric_comparison_table
from modules.utils.examples import get_text_example_names, get_text_example

st.set_page_config(page_title="Overview", page_icon="📊", layout="wide")

st.title("📊 Metrics Overview & Comparison")

st.markdown("""
Compare all 5 evaluation metrics side-by-side on the same text pair.
See how different metrics capture different aspects of quality.
""")

# Input section
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Ground Truth (Reference)")
    example_name = st.selectbox("Choose example:", ["Custom"] + get_text_example_names())
    
    if example_name != "Custom":
        example = get_text_example(example_name)
        ground_truth = st.text_area("Reference:", value=example.ground_truth, height=100)
        st.caption(example.description)
    else:
        ground_truth = st.text_area("Reference:", 
                                    value="The cat sat on the mat and looked outside at the birds.",
                                    height=100)

with col2:
    st.subheader("🤖 Model Prediction (Candidate)")
    if example_name != "Custom":
        prediction = st.text_area("Candidate:", value=example.prediction, height=100)
    else:
        prediction = st.text_area("Candidate:", 
                                  value="The cat was sitting on the mat and gazing at the birds outside.",
                                  height=100)

# Calculate all metrics
if st.button("🧮 Compare All Metrics", type="primary"):
    
    # Calculate each metric
    bleu_result = calculate_bleu(ground_truth, prediction)
    rogue_result = calculate_all_rogue(ground_truth, prediction)
    perplexity_result = calculate_perplexity_approximation(prediction, "medium")
    bert_result = calculate_bert_score(ground_truth, prediction)
    
    st.divider()
    
    # Summary cards
    st.subheader("📈 Metric Scores Summary")
    
    cols = st.columns(5)
    
    with cols[0]:
        st.metric("BLEU", f"{bleu_result['bleu']:.3f}")
        st.caption(interpret_bleu_score(bleu_result['bleu']))
    
    with cols[1]:
        st.metric("ROGUE-L", f"{rogue_result['rogueL']['f1']:.3f}")
        st.caption(interpret_rogue_score(rogue_result['rogueL']['f1']))
    
    with cols[2]:
        ppl = perplexity_result['perplexity']
        st.metric("Perplexity", f"{ppl:.1f}")
        st.caption(interpret_perplexity(ppl))
    
    with cols[3]:
        # MRR placeholder for comparison (would need QA setup)
        st.metric("MRR", "N/A")
        st.caption("Needs QA format")
    
    with cols[4]:
        st.metric("BERT Score", f"{bert_result['f1']:.3f}")
        st.caption(interpret_bert_score(bert_result['f1']))
    
    # Radar chart
    st.subheader("🎯 Metric Comparison Radar")
    
    # Normalize all to 0-1 scale
    radar_data = {
        "BLEU": bleu_result['bleu'],
        "ROGUE-L": rogue_result['rogueL']['f1'],
        "BERT Score": bert_result['f1'],
        # Normalize perplexity (inverse, lower is better, cap at 100)
        "Perplexity\n(inv)": max(0, 1 - perplexity_result['perplexity'] / 100)
    }
    
    fig = create_radar_chart(radar_data, "All Metrics Comparison")
    st.plotly_chart(fig, use_container_width=True)
    
    # Bar chart comparison
    st.subheader("📊 Side-by-Side Comparison")
    
    bar_data = {
        "BLEU": bleu_result['bleu'],
        "ROGUE-1": rogue_result['rogue1']['f1'],
        "ROGUE-L": rogue_result['rogueL']['f1'],
        "ROGUE-2": rogue_result['rogue2']['f1'],
        "BERT Score": bert_result['f1']
    }
    
    fig_bar = create_bar_chart(bar_data, "Lexical & Semantic Metrics")
    st.plotly_chart(fig_bar, use_container_width=True)
    
    # Detailed breakdown
    st.subheader("📋 Detailed Metric Analysis")
    
    tab1, tab2, tab3, tab4 = st.tabs(["BLEU Details", "ROGUE Details", "Perplexity", "BERT Score"])
    
    with tab1:
        st.markdown(f"**BLEU Score:** {bleu_result['bleu']:.4f}")
        st.markdown(f"- Brevity Penalty: {bleu_result['brevity_penalty']:.4f}")
        st.markdown(f"- Geo-Mean Precision: {bleu_result['geo_mean_precision']:.4f}")
        st.markdown("**N-gram Precisions:**")
        for i, p in enumerate(bleu_result['precisions'], 1):
            st.markdown(f"- {i}-gram: {p:.4f}")
    
    with tab2:
        st.markdown("**ROGUE Scores:**")
        for name, result in rogue_result.items():
            st.markdown(f"- {name}: F1={result['f1']:.4f}, P={result['precision']:.4f}, R={result['recall']:.4f}")
    
    with tab3:
        ppl = perplexity_result['perplexity']
        st.markdown(f"**Perplexity:** {ppl:.2f}")
        st.markdown(f"- Cross-Entropy: {perplexity_result['cross_entropy']:.4f}")
        st.markdown(f"- Tokens: {perplexity_result['num_tokens']}")
        st.info(interpret_perplexity(ppl))
    
    with tab4:
        st.markdown(f"**BERT Score F1:** {bert_result['f1']:.4f}")
        st.markdown(f"- Cosine Similarity: {bert_result['cosine_similarity']:.4f}")
        st.info(interpret_bert_score(bert_result['f1']))
    
    # Export section
    st.subheader("💾 Export Results")
    
    import json
    export_data = {
        "ground_truth": ground_truth,
        "prediction": prediction,
        "metrics": {
            "bleu": bleu_result['bleu'],
            "rogue1": rogue_result['rogue1']['f1'],
            "rogueL": rogue_result['rogueL']['f1'],
            "perplexity": perplexity_result['perplexity'],
            "bert_score": bert_result['f1']
        }
    }
    
    col_exp1, col_exp2 = st.columns(2)
    
    with col_exp1:
        st.download_button(
            "📥 Download JSON",
            json.dumps(export_data, indent=2),
            file_name="evaluation_results.json",
            mime="application/json"
        )
    
    with col_exp2:
        # CSV export
        import csv
        import io
        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["Metric", "Score"])
        for metric, score in export_data["metrics"].items():
            writer.writerow([metric, f"{score:.6f}"])
        
        st.download_button(
            "📥 Download CSV",
            csv_buffer.getvalue(),
            file_name="evaluation_results.csv",
            mime="text/csv"
        )

# Metric comparison table
st.divider()
show_metric_comparison_table()

# Guide
with st.expander("💡 How to Choose the Right Metric"):
    st.markdown("""
    **Quick Decision Guide:**
    
    | Task | Recommended Metric | Why |
    |------|---------------------|-----|
    | Machine Translation | **BLEU** | Industry standard, checks word-for-word accuracy |
    | Summarization | **ROGUE** | Focuses on recall (covering key points) |
    | Language Model | **Perplexity** | No reference needed, measures confidence |
    | Question Answering | **MRR** | Evaluates ranking quality |
    | Paraphrase Detection | **BERT Score** | Captures semantic similarity |
    | General Generation | **All 3 (BLEU+ROGUE+BERT)** | Covers lexical + semantic |
    
    **Pro Tip:** Use multiple metrics! A high BLEU but low BERT Score suggests 
    the model is copying words without understanding meaning.
    """)
