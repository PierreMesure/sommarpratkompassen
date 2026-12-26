# Topic modelling

## Rebuild the published catalogue

The December 2026 [catalogue](../data/nlp/topics.json) uses the
[reviewed mapping](../src/nlp/manual_hierarchy.py) of 500 clusters to 173 topics.

The merge requires four local files in `data/nlp/dec26/combined/` that
aren’t in Git.

- `topics_labeled.parquet`
- `chunk_topics.parquet`
- `episode_map.parquet`
- `related_episodes.parquet`

```sh
uv run python -m cli.topics.merge \
  --input-dir data/nlp/dec26/combined \
  --output-dir data/cache/review
cmp data/cache/review/topics.json data/nlp/topics.json
```

To preserve existing classifications when adding episodes, reuse the saved
K-means centres. Fitting a new model can renumber the clusters.

## Fit a new model

Requires [transcripts](transcripts.md), `data/episodes.parquet` and Apple
Silicon for the default encoder. Use a separate output directory to avoid
overwriting the published catalogue.

```sh
uv run python -m cli.topics.model --output-dir data/nlp/trial \
  --clusterer kmeans --n-topics 500
```

Review `data/nlp/trial/topic_report.md` before mapping the new clusters.
