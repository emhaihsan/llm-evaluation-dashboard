"""Perplexity evaluation page."""

import streamlit as st
import sys
sys.path.append('/Users/mymac/Documents/applyjob/supportProjects/llm-evaluation-dashboard')

from modules.metrics.perplexity import calculate_perplexity_approximation, interpret_perplexity, get_perplexity_grade
from modules.visualizations.charts import create_token_probability_chart, create_gauge_chart
from modules.visualizations.explanations import create_formula_expander

st.set_page_config(page_title="Perplexity", page_icon="🤔", layout="wide")

st.title("🤔 Perplexity Evaluation")

st.markdown("""
**Model Confidence Metric** — Measures how "confused" the model is when generating text.
Lower is better. No ground truth needed!

Best for: **Language Model Quality** assessment.
""")

# Input section
st.subheader("📝 Input Text for Perplexity Calculation")

# Model confidence selector
confidence_level = st.select_slider(
    "Simulate Model Confidence Level:",
    options=["Low (Confused)", "Medium", "High (Confident)"],
    value="Medium"
)

confidence_map = {
    "Low (Confused)": "low",
    "Medium": "medium", 
    "High (Confident)": "high"
}

# Text input
text_input = st.text_area(
    "Enter text to analyze:",
    value="The cat sat on the mat and looked outside at the birds flying in the sky.",
    height=100
)

# Example presets
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("📖 Fluent Text"):
        text_input = "The quick brown fox jumps over the lazy dog in the garden."
        confidence_level = "High (Confident)"
        st.rerun()

with col2:
    if st.button("🔀 Mixed Quality"):
        text_input = "The cat sat on mat and looked birds flying sky."
        confidence_level = "Medium"
        st.rerun()

with col3:
    if st.button("🌀 Nonsensical"):
        text_input = "Zxq sat mat looked birds quantum flying sky purple."
        confidence_level = "Low (Confused)"
        st.rerun()

# Calculate button
if st.button("🧮 Calculate Perplexity", type="primary"):
    result = calculate_perplexity_approximation(text_input, confidence_map[confidence_level])
    
    st.divider()
    
    # Main display
    col_gauge, col_info = st.columns([1, 2])
    
    with col_gauge:
        # Normalize for gauge (perplexity can be > 1)
        ppl = result['perplexity']
        gauge_value = min(ppl / 100, 1.0)  # Cap at 100 for display
        st.plotly_chart(create_gauge_chart(gauge_value, f"Perplexity: {ppl:.2f}", 0, 1), use_container_width=True)
    
    with col_info:
        st.subheader("📊 Perplexity Analysis")
        
        # Grade and interpretation
        grade = get_perplexity_grade(ppl)
        interpretation = interpret_perplexity(ppl)
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Perplexity", f"{ppl:.2f}")
            st.metric("Grade", grade)
        with col_b:
            st.metric("Cross-Entropy", f"{result['cross_entropy']:.3f}")
            st.metric("Avg Log-Prob", f"{result['avg_log_prob']:.3f}")
        
        st.info(f"**Interpretation:** {interpretation}")
    
    # Token-level breakdown
    st.subheader("📈 Token-Level Perplexity Breakdown")
    
    if result['token_details']:
        fig = create_token_probability_chart(result['token_details'])
        st.plotly_chart(fig, use_container_width=True)
        
        # Token table
        with st.expander("📋 Token Details Table"):
            token_data = []
            for detail in result['token_details']:
                token_data.append({
                    'Token': detail.get('token', 'N/A'),
                    'Probability': f"{detail['probability']:.4f}",
                    'Log-Prob': f"{detail['log_probability']:.4f}",
                    'Perplexity': f"{detail['perplexity_contrib']:.2f}"
                })
            
            st.table(token_data)
    
    # Educational section
    st.subheader("🎓 Understanding the Calculation")
    
    col_calc, col_interpret = st.columns(2)
    
    with col_calc:
        st.markdown("**Step-by-Step:**")
        st.markdown(f"""
        1. **Tokenize:** {result['num_tokens']} tokens
        2. **Get Probabilities:** P(token_i | previous tokens)
        3. **Log Transform:** log(P) for numerical stability
        4. **Average:** Mean of log probabilities
        5. **Exponentiate:** exp(-mean) = **{ppl:.2f}**
        """)
    
    with col_interpret:
        st.markdown("**What this means:**")
        st.markdown(f"""
        - At each step, the model had ~**{ppl:.0f}** choices
        - Lower = more confident predictions
        - Ideal: 1 (perfect prediction)
        - Typical good LM: 10-50
        - Random guessing: ~vocab_size (10k-100k)
        """)

# Formula section
create_formula_expander('perplexity')

# Additional info
st.divider()
with st.expander("💡 Perplexity vs Other Metrics"):
    st.markdown("""
    | Feature | Perplexity | BLEU/ROGUE |
    |---------|------------|------------|
    | **Needs Reference** | ❌ No | ✅ Yes |
    | **Measures** | Model confidence | Text similarity |
    | **Best for** | LM evaluation | Generation quality |
    | **Direction** | Lower is better | Higher is better |
    | **Range** | [1, ∞) | [0, 1] |
    
    **Key Insight:**
    Perplexity measures how well the model **predicts** the text, not how similar it is to a reference.
    A fluent, grammatical text can have low perplexity even if it says something completely different!
    """)
