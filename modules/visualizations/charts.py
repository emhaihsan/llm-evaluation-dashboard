"""Chart visualization utilities for metrics."""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from typing import List, Dict, Any


def create_radar_chart(metric_scores: Dict[str, float], 
                       title: str = "Metric Comparison") -> go.Figure:
    """Create a radar chart comparing multiple metrics.
    
    Args:
        metric_scores: Dictionary of metric name -> score (0-1)
        title: Chart title
        
    Returns:
        Plotly figure object
    """
    categories = list(metric_scores.keys())
    values = list(metric_scores.values())
    
    fig = go.Figure(data=go.Scatterpolar(
        r=values + [values[0]],  # Close the polygon
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(100, 149, 237, 0.3)',
        line=dict(color='rgb(100, 149, 237)', width=2),
        name='Scores'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickformat='.2f'
            )
        ),
        showlegend=False,
        title=title,
        height=500
    )
    
    return fig


def create_bar_chart(data: Dict[str, float], 
                     title: str = "Scores",
                     color_scale: str = "Blues") -> go.Figure:
    """Create a bar chart for metric scores.
    
    Args:
        data: Dictionary of label -> value
        title: Chart title
        color_scale: Plotly color scale name
        
    Returns:
        Plotly figure object
    """
    labels = list(data.keys())
    values = list(data.values())
    
    colors = px.colors.sequential.Blues[2:2+len(labels)]
    
    fig = go.Figure(data=[go.Bar(
        x=labels,
        y=values,
        marker_color=colors,
        text=[f'{v:.3f}' for v in values],
        textposition='auto'
    )])
    
    fig.update_layout(
        title=title,
        yaxis=dict(range=[0, 1], title="Score"),
        xaxis_title="Metric",
        height=400,
        showlegend=False
    )
    
    return fig


def create_ngram_precision_chart(precisions: List[float], 
                                  clipped_counts: List[int],
                                  total_counts: List[int]) -> go.Figure:
    """Create chart showing n-gram precision breakdown.
    
    Args:
        precisions: List of precision values for n=1,2,3,4
        clipped_counts: List of clipped n-gram counts
        total_counts: List of total n-gram counts
        
    Returns:
        Plotly figure object
    """
    n_values = [f"{i+1}-gram" for i in range(len(precisions))]
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("N-gram Precision", "Match Counts"),
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )
    
    # Precision bars
    fig.add_trace(
        go.Bar(x=n_values, y=precisions, 
               text=[f'{p:.3f}' for p in precisions],
               textposition='auto',
               marker_color='lightblue',
               name="Precision"),
        row=1, col=1
    )
    
    # Match counts
    fig.add_trace(
        go.Bar(x=n_values, y=clipped_counts, 
               text=clipped_counts,
               textposition='auto',
               marker_color='lightgreen',
               name="Clipped"),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Bar(x=n_values, y=[t - c for t, c in zip(total_counts, clipped_counts)], 
               text=[t - c for t, c in zip(total_counts, clipped_counts)],
               textposition='auto',
               marker_color='lightcoral',
               name="Non-matching"),
        row=1, col=2
    )
    
    fig.update_layout(
        barmode='stack',
        height=400,
        showlegend=True,
        title_text="BLEU N-gram Analysis"
    )
    
    fig.update_yaxes(title_text="Precision", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=2)
    
    return fig


def create_heatmap(similarity_matrix: List[List[float]],
                   x_labels: List[str],
                   y_labels: List[str],
                   title: str = "Similarity Matrix") -> go.Figure:
    """Create a heatmap for similarity visualization.
    
    Args:
        similarity_matrix: 2D array of similarity values
        x_labels: Labels for x-axis (candidate tokens)
        y_labels: Labels for y-axis (reference tokens)
        title: Chart title
        
    Returns:
        Plotly figure object
    """
    fig = go.Figure(data=go.Heatmap(
        z=similarity_matrix,
        x=x_labels,
        y=y_labels,
        colorscale='Blues',
        text=[[f'{v:.2f}' for v in row] for row in similarity_matrix],
        texttemplate='%{text}',
        textfont={"size": 10},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Candidate Tokens",
        yaxis_title="Reference Tokens",
        height=500,
        width=600
    )
    
    return fig


def create_ranking_visualization(ranked_items: List[Dict],
                                  correct_answer: str) -> go.Figure:
    """Create visualization for MRR ranking.
    
    Args:
        ranked_items: List of dicts with 'answer', 'rank', 'is_correct'
        correct_answer: The correct answer string
        
    Returns:
        Plotly figure object
    """
    ranks = [item['rank'] for item in ranked_items]
    answers = [item['answer'] for item in ranked_items]
    is_correct = [item['is_correct'] for item in ranked_items]
    
    colors = ['green' if c else 'gray' for c in is_correct]
    
    fig = go.Figure(data=[go.Bar(
        x=[f"#{r}" for r in ranks],
        y=[1.0 / r for r in ranks],
        text=answers,
        textposition='auto',
        marker_color=colors
    )])
    
    # Add correct answer highlight
    for i, correct in enumerate(is_correct):
        if correct:
            fig.add_annotation(
                x=i,
                y=1.0 / ranks[i] + 0.1,
                text="✓ CORRECT",
                showarrow=False,
                font=dict(color="green", size=12)
            )
    
    fig.update_layout(
        title="Answer Ranking (Reciprocal Rank Score)",
        yaxis=dict(title="Reciprocal Rank", range=[0, 1.2]),
        xaxis=dict(title="Rank Position"),
        height=400,
        showlegend=False
    )
    
    return fig


def create_token_probability_chart(token_details: List[Dict]) -> go.Figure:
    """Create chart showing per-token perplexity contribution.
    
    Args:
        token_details: List of dicts with 'token', 'probability', 'perplexity_contrib'
        
    Returns:
        Plotly figure object
    """
    tokens = [detail.get('token', f'token_{i}') for i, detail in enumerate(token_details)]
    probs = [detail['probability'] for detail in token_details]
    perps = [detail['perplexity_contrib'] for detail in token_details]
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Token Probabilities", "Perplexity Contribution"),
        vertical_spacing=0.15
    )
    
    # Probability bars
    colors = ['lightgreen' if p > 0.7 else 'orange' if p > 0.4 else 'lightcoral' for p in probs]
    fig.add_trace(
        go.Bar(x=tokens, y=probs, marker_color=colors, name="Probability"),
        row=1, col=1
    )
    
    # Perplexity bars
    fig.add_trace(
        go.Bar(x=tokens, y=perps, marker_color='lightblue', name="Perplexity"),
        row=2, col=1
    )
    
    fig.update_layout(height=600, showlegend=False)
    fig.update_yaxes(title_text="Probability", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="Perplexity", row=2, col=1)
    
    return fig


def create_gauge_chart(value: float, 
                      title: str,
                      min_val: float = 0,
                      max_val: float = 1) -> go.Figure:
    """Create a gauge chart for single metric display.
    
    Args:
        value: Value to display
        title: Chart title
        min_val: Minimum value
        max_val: Maximum value
        
    Returns:
        Plotly figure object
    """
    # Determine color based on value
    if value >= 0.7:
        color = "green"
    elif value >= 0.4:
        color = "orange"
    else:
        color = "red"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title},
        gauge={
            'axis': {'range': [min_val, max_val]},
            'bar': {'color': color},
            'steps': [
                {'range': [min_val, max_val*0.33], 'color': 'lightcoral'},
                {'range': [max_val*0.33, max_val*0.67], 'color': 'lightyellow'},
                {'range': [max_val*0.67, max_val], 'color': 'lightgreen'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': value
            }
        }
    ))
    
    fig.update_layout(height=300)
    
    return fig
