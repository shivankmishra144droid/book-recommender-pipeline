# Two-Stage Hybrid Book Recommendation Pipeline

An end-to-end recommendation engine implementing a modern **retrieve-then-rank** architecture for personalized book discovery on **1.1M+ user–book interactions**.

## Architecture Overview

Production systems at YouTube, Pinterest, and Netflix separate **retrieval** from **ranking** to stay fast at scale. This project follows the same pattern:

### Stage 1: Candidate Generation (Retrieval)
- **Algorithm:** User-based collaborative filtering with sparse cosine similarity
- **Goal:** Narrow the catalog to ~30 high-potential candidates per user
- **Fallback:** Popularity-weighted global top books for sparse / cold-start users

### Stage 2: Re-Ranking (Scoring)
- **Algorithm:** XGBoost Ranker (`rank:pairwise` objective)
- **Features:** User age, author, publisher, publication year
- **Goal:** Precisely score and order the Stage 1 candidate pool

```
User request
    │
    ▼
┌─────────────────────────┐
│  Stage 1: User-Based CF │  →  ~30 candidates
│  + popularity fallback  │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│  Stage 2: XGBoost Ranker│  →  top-N recommendations
└─────────────────────────┘
```

## Dataset

This project uses the [Book-Crossing Dataset](http://www2.informatik.uni-freiburg.de/~cziegler/BX/). Download and place these files in the `data/` folder:

| File | Description |
|------|-------------|
| `Ratings.csv` | User–book ratings |
| `Books.csv` | Book metadata (title, author, year, publisher) |
| `Users.csv` | User metadata (age) |

> **Note:** CSV files are gitignored because of size. Each clone must add the dataset locally.

## Repository Structure

```
book-recommendation/
├── data/                  # Place dataset CSVs here (not committed)
├── notebooks/
│   └── book_recommendation_pipeline.ipynb
├── output/                # Generated mappings, matrix exports, results
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/shivankmishra144droid/book-recommender-pipeline.git
   cd book-recommender-pipeline
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add the dataset**  
   Copy `Ratings.csv`, `Books.csv`, and `Users.csv` into the `data/` directory.

4. **Run the pipeline**
   ```bash
   jupyter notebook notebooks/book_recommendation_pipeline.ipynb
   ```
   Run all cells in order. Results are written to `output/final_hybrid_recommendations.csv`.

## Impact

Large book catalogs create **choice overload** — readers struggle to find relevant titles among millions of options. This pipeline:

- **Personalizes discovery** by surfacing books aligned with similar readers' tastes
- **Handles cold-start users** via popularity fallback when interaction history is sparse
- **Improves relevance** by re-ranking candidates with user and book metadata

## Tech Stack

- Python, Pandas, NumPy
- SciPy sparse matrices
- scikit-learn (LibSVM I/O)
- XGBoost (learning-to-rank)
- Jupyter Notebook

## Future Enhancements

- [ ] Refactor into modular `train.py` / `inference.py` scripts
- [ ] Add evaluation metrics (Precision@K, NDCG)
- [ ] Experiment with embedding-based retrieval (two-tower models) for Stage 1
- [ ] Hyperparameter tuning for the XGBoost ranker

## License

MIT (update as needed)
