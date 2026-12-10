# Business Entity Resolution | Amazon ML Challenge 2026

Link noisy business names and addresses from two independent sources to a deduplicated reference source. Each Source 1 business can match zero, one, or several records from Sources 2 and 3.

Our team placed in the **Top 500 (Top 2%) among 25,000+ teams** in the Amazon ML Challenge 2026.

The challenge data contains **12,527,040 training records** across the US and India and **11,702,133 test records** across the US, India, and France. The test set includes France as an unseen market.

## Reported challenge-run results

| Metric | 20% Source 1 development holdout |
|---|---:|
| Blocking recall after pruning and candidate rescue | 98.99% |
| Macro F0.5, stacked ensemble | 0.9898 |
| Macro precision, stacked ensemble | 99.64% |
| Macro recall, stacked ensemble | 97.31% |

The original challenge run produced these results on the development holdout used for model selection and calibration. Test labels are unavailable. The [notebook](amazonml2026.ipynb) includes a later correction to E5 input formatting when loading local checkpoints. See the [methodology](methodology.md) for the validation protocol and model comparisons.

## How the pipeline works

1. Normalize names and addresses. Build an IDF-weighted lexical index for each country and use fine-tuned multilingual E5 for targets with weak or ambiguous lexical evidence.
2. Keep up to six learned XGBoost candidates per target, then rescue the best lexical candidate and up to two dense candidates.
3. Score the retained pairs with XGBoost using pair similarity, rank, and sibling features. For uncertain top-ranked pairs, add mmBERT scores through a logistic stacker.
4. Choose a set of links for each Source 1 entity by maximizing expected F0.5. If two entities claim the same target, keep the link with the higher recalibrated score.

## Reproduce a run

Use **Python 3.12** and the seven challenge TSVs. The archived run used **two NVIDIA Tesla T4 GPUs** and about **30 GiB of host RAM** and took about **295 minutes**. Allow several hours and use a scratch volume with room for multi-gigabyte feature matrices and model checkpoints. The full configuration can download the two pretrained checkpoints from Hugging Face on first use.

### 1. Set up the environment

Run these commands from the directory containing `requirements.txt`. The example uses CUDA 12.4. Choose the wheel that matches your driver using the [PyTorch 2.6 installation reference](https://pytorch.org/get-started/previous-versions/#v260).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install ipykernel
python -m pip check
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and use `.\.venv\Scripts\python.exe` for the three pip commands. Open the notebook with that environment as the kernel.

For a CPU trial on a small dataset, install the [PyTorch CPU wheel](https://pytorch.org/get-started/previous-versions/#v260). The full dataset was sized for the recorded GPU environment.

### 2. Point the notebook at the data

Use the extracted `student_resource` directory as the data root. The notebook searches below that directory for the TSVs and the optional official validator.

```text
student_resource/
  dataset/
    train/
      train_source1.tsv
      train_source2.tsv
      train_source3.tsv
      train_ground_truth.tsv
    test/
      test_source1.tsv
      test_source2.tsv
      test_source3.tsv
  utils/
    validate_submission.py
```

Set paths in a notebook cell before running Configuration.

```python
import os

os.environ["ER_DATA_ROOT"] = "/path/to/student_resource"
os.environ["ER_OUT"] = "./output"
os.environ["ER_WORK"] = "./work"
```

Open `amazonml2026.ipynb` in the configured kernel and run the cells in order. For the original Kaggle setup, select two T4 GPUs, attach the challenge files, and set `ER_DATA_ROOT` to their directory under `/kaggle/input`. Install the pinned dependencies in that kernel before running Configuration.

For a small CPU smoke run, use a fixture with labeled links and nonlinks, enough Source 1 entities for both split halves, and matching country labels. Set `ER_USE_DENSE=false`, `ER_USE_CE=false`, and `ER_FULL_RETRAIN=false` before Configuration. This exercises the lexical, XGBoost, decoding, and output paths. Use a different `ER_OUT` directory for each concurrent run.

### 3. Inspect the outputs

| File | Contents |
|---|---|
| `output/matching_results.tsv` | Final matches, as `source1_entity_id` and `matched_entity_ids` |
| `output/candidate_pairs.tsv` | Retained candidates fed into Stage 2, as `source1_entity_id` and `candidate_entity_ids` |
| `output/validation_metrics.json` | Blocking recall, development comparisons, and metrics for the final decoder fit |
| `output/run_config.json` | Effective settings, selected variant, elapsed time, test pair counts, and validator status |

The two TSVs include one row per test Source 1 ID, with comma-separated targets in the second column. An empty list is represented by an empty field. Internal checks cover ID validity and candidate membership. The notebook runs the official validator when it finds a single copy under the data root. The validator checks the submission structure. Inspect the JSON metrics for scores.

