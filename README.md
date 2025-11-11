# Any2Vec Recommender Framework

A modular recommendation system built on top of Word2Vec-style embeddings.  
It provides tools for loading, managing, and using vector-based recommendation models across different domains (e.g., movies, lists, or people).  

This framework is built for scalability, reproducibility, and interpretability in embedding-driven recommendation pipelines.

---

## 📦 Features

- **Generalized Recommender Base Class** – Shared logic for asset management and caching.
- **Word2Vec / Any2Vec Integration** – Use pre-trained Gensim models for similarity and clustering.
- **Flexible Recommendation Modes**
  - Seed-wise similarity ranking
  - Vector-averaged multi-input recommendation
- **Group-based clustering** – Supports `kmeans`, `birch`, `agglomerative`, and random grouping.
- **Hierarchical Item Assignment** – Assign items to global "vibe" groups or dynamically clustered sets.
- **TMDb Integration** – Option to pull recommendations directly from the TMDb API.
- **GCS Integration** – Automated asset fetching from Google Cloud Storage.

---

## 🧠 Core Architecture

### `any2vec.py`
Implements the main embedding-based recommender logic.  
Defines:
- Model loaders (`load_any2vec_model`)
- Similarity and clustering utilities
- Multiple recommender subclasses:
  - `MovieRecommender`
  - `LetterboxdRecommenderV5/V6`
  - `GPTAdaRecommender`
  - `LetterboxdListRecommender`
  - `LetterboxdComboRecommender`

Each uses different pre-trained models via configurable asset paths.

---

### `base.py`
Defines `BaseRecommender`, the abstract superclass providing:
- Asset caching
- Environment variable loading
- Required method definitions for:
  - `get_recommendations`
  - `pairwise_scores`
  - `group_items`

---

### `env.py`
Loads environment variables and constants such as:
- `MOVIERECS_ASSET_BUCKET`
- `MOVIERECS_CACHE_PATH`
- `TMDB_API_KEY`

These define runtime configuration for storage and external API access.

---

### `filters.py`
Contains post-processing utilities like:
- `dedupe()` – Removes duplicate results and self-matches
- `domain_test()` – Separates valid vs. missing items based on model coverage
- `CollectionFilter` – Filters movie recommendations using vote and collection metadata.

---

### `gcs.py`
Utility layer for downloading assets from **Google Cloud Storage (GCS)**:
- `download_blob()`
- `download_blob_to_file()`

---

### `models.py`
Defines data schemas using **Pydantic**:
- `Uri` – Standardized string identifiers (`namespace:entity:gid`)
- `Group`, `Groups`, and `GlobalVibes` – Grouping structures for clustering and vibe-based recommendations.

---

### `pools.py`
Implements reusable **entity pools**, e.g., top-rated movies from Letterboxd.  
Handles lazy loading and caching of predefined sets from JSON files.

---

### `tmdb.py`
API-driven recommender that fetches movie recommendations via the **TMDb API**.  
Implements `TMDbRecommender` as an alternative to embedding-based models.

---

### `uri.py`
Defines a robust `Uri` class for handling and validating namespaced entity identifiers (e.g. `tmdb:movie:550`).

---

### `utils.py`
General-purpose utilities:
- Identifier conversion (`gid_to_uri`, `uri_to_gid`)
- Deduplication by group
- GCS asset fetch and local caching logic.

