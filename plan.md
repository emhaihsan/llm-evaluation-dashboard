# LLM Evaluation Metrics Dashboard

A comprehensive Streamlit-based educational dashboard demonstrating 5 key LLM evaluation metrics (BLEU, ROGUE, Perplexity, MRR, BERT Score) with interactive visualizations and mathematical explanations.

## Project Structure

```
llm-evaluation-dashboard/
├── app.py                          # Main entry point with page routing
├── pages/
│   ├── 01_overview.py              # Comparison dashboard (all metrics)
│   ├── 02_bleu_score.py            # BLEU detailed page
│   ├── 03_rogue_score.py           # ROGUE detailed page
│   ├── 04_perplexity.py            # Perplexity detailed page
│   ├── 05_mrr.py                   # MRR detailed page
│   └── 06_bert_score.py            # BERT Score detailed page
├── modules/
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── bleu.py                 # BLEU implementation with n-gram precision
│   │   ├── rogue.py                # ROGUE variants (N, L, S, SU, W)
│   │   ├── perplexity.py           # Perplexity calculation
│   │   ├── mrr.py                  # Mean Reciprocal Rank
│   │   └── bert_score.py           # BERT-based similarity
│   ├── visualizations/
│   │   ├── __init__.py
│   │   ├── charts.py               # Plotly charts for metrics
│   │   └── explanations.py         # Mathematical formula displays
│   └── utils/
│       ├── __init__.py
│       ├── text_processing.py      # Tokenization helpers
│       └── examples.py             # Sample ground truth/prediction pairs
├── data/
│   └── sample_evaluations.json     # Pre-loaded test cases
├── requirements.txt
└── README.md
```

## Key Features

### 1. Overview Page (Comparison Dashboard)
- Side-by-side input for Ground Truth vs Predicted text
- Radar chart showing all 5 metrics simultaneously
- Metric cards with scores and grade interpretation
- Export results to JSON/CSV

### 2. Individual Metric Pages (Educational Focus)
Each page includes:
- **Interactive Calculator**: Input custom text, see real-time score
- **Step-by-Step Breakdown**: Visual walkthrough of calculation
- **Mathematical Formula**: LaTeX-rendered equations
- **Visual Explanations**: Color-coded n-gram matching, alignment matrices
- **Preset Examples**: 3-4 curated examples demonstrating edge cases

## Metric Implementations

### BLEU Score
- **Features**: N-gram precision (1-4), brevity penalty visualization
- **UI**: Highlight matching n-grams, show precision@N breakdown
- **Formula**: `BP × exp(Σ w_n × log(p_n))`

### ROGUE Score (5 Variants)
- **ROGUE-N**: Unigram/bigram overlap (precision/recall/F1)
- **ROGUE-L**: Longest Common Subsequence visualization
- **ROGUE-S**: Skip-bigram matching
- **ROGUE-SU**: Unigram + Skip-bigram combined
- **ROGUE-W**: Weighted LCS with consecutive bonus
- **UI**: Alignment view showing matched sequences

### Perplexity
- **Features**: Next-token probability visualization
- **Note**: Simulated with API-based approximation (no model weights required)
- **UI**: Token-by-token probability breakdown

### MRR (Mean Reciprocal Rank)
- **Features**: Multi-query ranking evaluation
- **UI**: Ranked list visualization with position highlighting
- **Use case**: QA/retrieval system evaluation

### BERT Score
- **Features**: Embedding-based semantic similarity
- **Implementation**: Using `bert-score` library or sentence-transformers
- **UI**: Token alignment heatmap with cosine similarity matrix

## Tech Stack

| Component | Library |
|-----------|---------|
| UI Framework | Streamlit |
| Math Rendering | `st.latex()` + custom CSS |
| Visualizations | Plotly (interactive), Matplotlib (static) |
| NLP/Metrics | NLTK, rouge-score, bert-score, evaluate |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Utils | Pandas, NumPy |

## Implementation Phases

### Phase 1: Core Structure (Day 1)
- Project scaffolding
- Page routing system
- Shared sidebar navigation
- Common utilities (tokenization, text processing)

### Phase 2: BLEU + ROGUE (Day 2)
- BLEU with n-gram visualization
- ROGUE-N and ROGUE-L implementations
- Step-by-step calculation displays
- Educational content with examples

### Phase 3: Perplexity + MRR (Day 3)
- Perplexity calculator (approximation)
- MRR ranking visualization
- Interactive test case builder

### Phase 4: BERT Score + Polish (Day 4)
- BERT embedding similarity
- Token alignment visualization
- Overview comparison page
- Export functionality

### Phase 5: Documentation (Day 5)
- README with screenshots
- Docstrings for all functions
- Deployment to HuggingFace Spaces
- CV integration

## CV Integration

Add to Technical Projects section:

```
\projectHeading
  {LLM Evaluation Metrics Dashboard}{\href{https://huggingface.co/spaces/...}{Live Demo}}{Python, Streamlit, NLTK, Plotly}
\begin{itemize}[leftmargin=0.15in, label={--}, nosep]
    \small{\resumeItem{Built interactive educational dashboard demonstrating 5 key NLP evaluation metrics: BLEU, ROGUE, Perplexity, MRR, BERT Score.}}
    \small{\resumeItem{Implemented step-by-step visualizations showing n-gram matching, longest common subsequences, and embedding similarity alignment.}}
    \small{\resumeItem{Created comparison framework for evaluating text generation quality across lexical and semantic dimensions.}}
\end{itemize}
```

## Key Learning Outcomes (for interviews)

1. **BLEU**: Understanding precision vs recall trade-offs, brevity penalty importance
2. **ROGUE**: Why recall matters for summarization, LCS vs n-gram approaches
3. **Perplexity**: Model confidence interpretation, relationship to cross-entropy
4. **MRR**: Ranking evaluation for retrieval systems
5. **BERT Score**: Semantic similarity beyond lexical overlap

## Deployment

- Primary: HuggingFace Spaces (free, quick setup)
- Fallback: Streamlit Community Cloud
- README badges: Live Demo | MIT License

## Notes

- All metrics use established libraries (don't reinvent, wrap and visualize)
- Focus on educational value: "show the math, not just the score"
- Mobile-responsive design (Streamlit handles most of this)
- No API keys required for core functionality
