"""Mean Reciprocal Rank (MRR) evaluation page."""

import streamlit as st
import sys
sys.path.append('/Users/mymac/Documents/applyjob/supportProjects/llm-evaluation-dashboard')

from modules.metrics.mrr import calculate_mrr, calculate_reciprocal_rank, interpret_mrr, get_mrr_grade
from modules.visualizations.charts import create_ranking_visualization, create_gauge_chart
from modules.visualizations.explanations import create_formula_expander
from modules.utils.examples import get_mrr_example_names, get_mrr_example

st.set_page_config(page_title="MRR", page_icon="📊", layout="wide")

st.title("📊 Mean Reciprocal Rank (MRR)")

st.markdown("""
**Ranking Quality Metric** — Measures how well a model ranks the correct answer.
Best for: **Question Answering** and **Information Retrieval** systems.
""")

# Mode selector
mode = st.radio("Evaluation Mode:", ["Single Query", "Multiple Queries (Batch)"])

if mode == "Single Query":
    # Single query input
    st.subheader("📝 Single Query Evaluation")
    
    # Example selector
    example_name = st.selectbox("Choose example:", ["Custom"] + get_mrr_example_names())
    
    if example_name != "Custom":
        example = get_mrr_example(example_name)
        question = st.text_input("Question:", value=example.get("question", ""))
        correct_answer = st.text_input("Correct Answer:", value=example.get("correct_answer", ""))
        default_ranked = "\n".join(example.get("ranked_answers", []))
        st.caption(f"Example: {example.get('description', '')}")
    else:
        question = st.text_input("Question:", value="What is the capital of France?")
        correct_answer = st.text_input("Correct Answer:", value="Paris")
        default_ranked = "London\nParis\nBerlin\nMadrid"
    
    # Ranked answers input
    st.markdown("**Ranked Answers (one per line, best first):**")
    ranked_input = st.text_area("", value=default_ranked, height=150)
    ranked_answers = [line.strip() for line in ranked_input.split("\n") if line.strip()]
    
    if st.button("🧮 Calculate RR", type="primary"):
        result = calculate_reciprocal_rank(ranked_answers, correct_answer)
        
        st.divider()
        
        col_gauge, col_details = st.columns([1, 2])
        
        with col_gauge:
            rr = result['reciprocal_rank']
            st.plotly_chart(create_gauge_chart(rr, "Reciprocal Rank"), use_container_width=True)
        
        with col_details:
            st.subheader("📊 Query Results")
            
            if result['found']:
                st.success(f"✅ Correct answer found at position **#{result['rank']}**")
                st.markdown(f"**Reciprocal Rank:** {rr:.4f}")
                grade = get_mrr_grade(rr)
                st.markdown(f"**Grade:** {grade}")
                st.markdown(f"**Quality:** {interpret_mrr(rr)}")
            else:
                st.error(f"❌ Correct answer '{correct_answer}' not found in top {len(ranked_answers)}")
                st.markdown("**Reciprocal Rank:** 0.0")
        
        # Ranking visualization
        st.subheader("🔍 Answer Ranking Visualization")
        
        ranked_items = [
            {"rank": i+1, "answer": ans, "is_correct": ans.lower() == correct_answer.lower()}
            for i, ans in enumerate(ranked_answers)
        ]
        
        if ranked_items:
            fig = create_ranking_visualization(ranked_items, correct_answer)
            st.plotly_chart(fig, use_container_width=True)
        
        # Show the list
        st.markdown("**Ranked List:**")
        for i, answer in enumerate(ranked_answers, 1):
            is_correct = answer.lower() == correct_answer.lower()
            icon = "✅" if is_correct else f"{i}."
            score = f"(RR: {1.0/i:.4f})" if is_correct else ""
            st.markdown(f"{icon} **{answer}** {score}")

else:
    # Batch mode
    st.subheader("📝 Batch Query Evaluation")
    
    st.markdown("Enter multiple queries as JSON or use preset:")
    
    preset = st.selectbox("Preset batch:", ["Custom", "Mixed Quality", "All Perfect", "All Poor"])
    
    if preset == "Mixed Quality":
        default_json = '''[
  {"question": "Capital of France?", "ranked_answers": ["Paris", "London", "Berlin"], "correct_answer": "Paris"},
  {"question": "Capital of Japan?", "ranked_answers": ["Beijing", "Tokyo", "Seoul"], "correct_answer": "Tokyo"},
  {"question": "Capital of UK?", "ranked_answers": ["London", "Paris", "Berlin"], "correct_answer": "London"},
  {"question": "Capital of Italy?", "ranked_answers": ["Madrid", "Rome", "Paris"], "correct_answer": "Rome"}
]'''
    elif preset == "All Perfect":
        default_json = '''[
  {"question": "Q1", "ranked_answers": ["A", "B", "C"], "correct_answer": "A"},
  {"question": "Q2", "ranked_answers": ["X", "Y", "Z"], "correct_answer": "X"},
  {"question": "Q3", "ranked_answers": ["Yes", "No", "Maybe"], "correct_answer": "Yes"}
]'''
    elif preset == "All Poor":
        default_json = '''[
  {"question": "Q1", "ranked_answers": ["A", "B", "C"], "correct_answer": "D"},
  {"question": "Q2", "ranked_answers": ["X", "Y", "Z"], "correct_answer": "W"}
]'''
    else:
        default_json = '[\n  {"question": "Q1", "ranked_answers": ["A", "B"], "correct_answer": "A"}\n]'
    
    json_input = st.text_area("Queries (JSON array):", value=default_json, height=200)
    
    if st.button("🧮 Calculate MRR", type="primary"):
        try:
            import json
            queries = json.loads(json_input)
            result = calculate_mrr(queries)
            
            st.divider()
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("MRR", f"{result['mrr']:.4f}")
            with col2:
                st.metric("Top-1 Accuracy", f"{result['top1_accuracy']:.1%}")
            with col3:
                st.metric("Top-3 Accuracy", f"{result['top3_accuracy']:.1%}")
            with col4:
                st.metric("Found Rate", f"{result['found_rate']:.1%}")
            
            # Interpretation
            st.info(f"**Overall Quality:** {interpret_mrr(result['mrr'])}")
            
            # Query details
            st.subheader("📋 Query Details")
            
            for detail in result['query_details']:
                with st.expander(f"Q: {detail['question'][:50]}... (RR: {detail['reciprocal_rank']:.4f})"):
                    st.markdown(f"**Question:** {detail['question']}")
                    st.markdown(f"**Correct Answer:** {detail['correct_answer']}")
                    
                    if detail['found']:
                        st.markdown(f"**Rank:** #{detail['rank']}")
                        st.markdown(f"**Reciprocal Rank:** {detail['reciprocal_rank']:.4f}")
                    else:
                        st.markdown("**Status:** Not found in ranked list")
                    
                    st.markdown("**Top Rankings:**")
                    for i, ans in enumerate(detail['ranked_answers'][:5], 1):
                        is_correct = ans.lower() == detail['correct_answer'].lower()
                        icon = "✅" if is_correct else f"{i}."
                        st.markdown(f"{icon} {ans}")
            
            # Bar chart of RR scores
            st.subheader("📊 Reciprocal Rank Distribution")
            
            import plotly.graph_objects as go
            fig = go.Figure(data=[go.Bar(
                x=[f"Q{i+1}" for i in range(len(result['reciprocal_ranks']))],
                y=result['reciprocal_ranks'],
                text=[f'{rr:.3f}' for rr in result['reciprocal_ranks']],
                textposition='auto',
                marker_color=['green' if rr > 0 else 'red' for rr in result['reciprocal_ranks']]
            )])
            fig.update_layout(
                title="Reciprocal Rank per Query",
                yaxis=dict(title="Reciprocal Rank", range=[0, 1.1]),
                xaxis_title="Query"
            )
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error parsing JSON: {e}")

# Formula section
create_formula_expander('mrr')

# Additional info
st.divider()
with st.expander("💡 When to Use MRR"):
    st.markdown("""
    **MRR is ideal for:**
    - **Question Answering**: Does the system rank the correct answer highly?
    - **Search Engines**: Are relevant results in the top positions?
    - **Recommendation Systems**: Is the relevant item recommended early?
    
    **vs Accuracy:**
    - Accuracy: "Is the first answer correct?" (harsh)
    - MRR: "How high is the correct answer ranked?" (nuanced)
    
    **Example:**
    - Top-1 Accuracy of 60% means 60% of queries have correct answer at #1
    - MRR of 0.6 means on average, correct answer is at position ~1.67
    """)
