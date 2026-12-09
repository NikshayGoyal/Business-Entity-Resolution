# Business Entity Resolution | Amazon ML Challenge 2026

## 1. Executive summary

We link records from Sources 2 and 3 to deduplicated Source 1 businesses using a country-specific retrieval and reranking pipeline. Selective dense retrieval and candidate rescue recover plausible links before the final models score them. A decoder then chooses links at the Source 1 level using the challenge's precision-weighted metric. The original run reported **0.9898 macro F0.5** on a 20% Source 1 development holdout.

## 2. Data and problem definition

A Source 1 entity may have zero, one, or several links. Records can differ in abbreviations, legal suffixes, spelling, word order, transliteration, and address detail. The pipeline uses the supplied business names, addresses, country labels, source indicators, and training links. No external business lookup or data enrichment is used.

| Split | Source 1 | Source 2 | Source 3 | Total | Countries |
|---|---:|---:|---:|---:|---|
| Train | 2,206,821 | 5,034,616 | 5,285,603 | 12,527,040 | US, India |
| Test | 1,732,544 | 4,887,273 | 5,082,316 | 11,702,133 | US, India, France |

Normalization folds Unicode, lowercases text, strips punctuation, and builds separate token views for names, addresses, acronyms, phonetic keys, and numeric fields. Canonical abbreviations and legal-form filtering improve lexical comparisons. Frequent alias substitutions are learned from positive links attached to fit entities. The notebook builds country indices from observed labels, so the test-only France partition has its own candidate index.

## 3. Candidate generation

```mermaid
flowchart TD
    records[Source 1 references and Source 2/3 targets] --> normalize[Normalize and partition by country]
    normalize --> lexical[Multi-view lexical retrieval]
    lexical -->|Weak or ambiguous results| dense[E5 dense retrieval]
    lexical --> prune[XGBoost pruning and candidate rescue]
    dense --> prune
    prune --> candidates[Candidate TSV]
    prune --> gbdt[XGBoost pair and context scores]
    gbdt --> stack[Stacked GBDT and mmBERT scores]
    stack --> decode[Expected F0.5 decoder]
    decode --> matching[Matching TSV]
```

- **Lexical retrieval.** A Numba inverted index queries Source 1 within the target's country. It scores frequency-capped, IDF-weighted terms from name, address, and combined views. Postal codes, token combinations, phonetic keys, and character n-grams capture different kinds of variation.
- **Dense retrieval.** `intfloat/multilingual-e5-small` is contrastively fine-tuned using one positive per reference entity, lexical hard negatives, and in-batch negatives. Targets with weak lexical scores or a small gap between their top lexical hits use exact inner-product search over normalized embeddings. Dense search handles up to half of the targets within each country by default and can shard the reference embeddings across both GPUs.
- **Pruning and rescue.** A Stage 1 XGBoost binary scorer keeps up to six candidates per target while always keeping its highest-scoring candidate if it has any. The best lexical result and the top two dense results are then retained even if the learned pass dropped them. The resulting cap is **nine distinct Source 1 candidates per target**. Candidate output is grouped by Source 1, so a single output row can contain more than nine target IDs.

## 4. Pair scoring and decoding

| Stage | Method |
|---|---|
| Stage 2 | XGBoost over lexical overlap, edit similarity, phonetic and address-number agreement, source indicators, and context from Stage 1 scores |
| Stage 3 | XGBoost with Stage 2 score context and sibling evidence from other target records linked to the same candidate reference |
| Cross-encoder | Up to two `jhu-clsp/mmBERT-base` models fine-tuned on hard pairs from complementary fit folds. They score only the top-ranked pairs within the uncertainty band. |
| Stacker | Logistic regression over the GBDT logit, the mean available cross-encoder logit, and their product. Other pairs retain the GBDT score. |
| Decoder | After logit recalibration, compare the expected F0.5 of ranked prefixes for each reference entity. Include the empty prediction, then resolve target conflicts using the highest recalibrated score. |

For a Source 1 entity with `m` true links, `k` predicted links, and `TP` correctly predicted links, the score is `1.25 * TP / (0.25 * m + k)`. An empty prediction scores 1 when `m = 0`. The decoder estimates this score from the retained candidates. It uses a dynamic program over Bernoulli probabilities and can mix in a correlated model where the true set is a score-ranked prefix.

## 5. Validation and results

The split holds out 20% of Source 1 entities, stratified by country and by true link count (0, 1, or 2+), using seed 2026. The retriever, GBDTs, and cross-encoders fit on labels from fit entities during the comparison. Candidate retrieval indexes unlabeled records from both partitions. The notebook cross-fits the calibration, stacker, and decoder over two validation halves. These two steps reuse the same halves. When tuning the decoder for one half, the stacker that generated its tuning scores may have used labels from the half it will evaluate on. The variant is also selected using this holdout. Treat the results as **development estimates**.

### Historical results from the original challenge run

| Variant | Macro F0.5 | Macro precision | Macro recall |
|---|---:|---:|---:|
| Stage 2 with global threshold | 0.9811 | 0.9894 | 0.9617 |
| Stage 2 with expected F0.5 decoder | 0.9814 | 0.9906 | 0.9592 |
| Stage 3 GBDT | 0.9843 | 0.9924 | 0.9644 |
| mmBERT in the uncertainty band | 0.9827 | 0.9930 | 0.9572 |
| Stacked ensemble | **0.9898** | **0.9964** | **0.9731** |

Blocking recall after pruning and rescue was reported at **0.9899**. This measures the fraction of true validation links retained as candidates. The other three columns average scores per Source 1 entity, including singletons. The ensemble improved macro F0.5 by **0.0055** over Stage 3 alone. The original run took about **295 minutes** on two Tesla T4 GPUs with about 30 GiB of host memory.

The archived test files contain **17,783,255 candidate pairs** and **5,867,166 predicted links**, with 1,732,544 Source 1 rows in each TSV. Both files passed the official structural validator. A separate check confirmed that every candidate ID exists in the test sources, every predicted link is a retained candidate, and each matched target is assigned to one Source 1 entity.

### What the errors and metrics can establish

- A true link removed by blocking is unrecoverable. The notebook reports lexical, post-union, and post-pruning recall by validation country, along with the best F0.5 the candidate set could achieve.
- The reported aggregate results do not quantify false-merge patterns, rescue-only gains, or accuracy on France. France has no labeled examples in the validation split. No row-level error audit was included in the supplied run artifacts.
- The notebook calibrates a final decoder on the whole validation partition and can refit Stages 2 and 3 on all labeled entities. A separately budgeted E5 continuation can also use all labels. The final decoder's in-sample metrics are stored separately in `validation_metrics.json`.

## 6. Reproduction

[README.md](README.md) describes the input files, runtime, and output format. [requirements.txt](requirements.txt) holds the direct dependencies. `amazonml2026.ipynb` is the entry point, under `src/` in the original submission layout.

The pretrained checkpoints are MIT-licensed. See the [multilingual E5 model card](https://huggingface.co/intfloat/multilingual-e5-small) and the [mmBERT model card](https://huggingface.co/jhu-clsp/mmBERT-base). The refined notebook uses the same E5 query and passage prefixes when loading a saved checkpoint as it does during fine-tuning. The table above records the original run and has yet to be refreshed for this correction.
