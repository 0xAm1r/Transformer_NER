# Résumé NER with DistilBERT

This project extracts names, employers, job titles, skills and education details from English résumés. Give it a plain text file and it returns the entities as JSON, including their positions in the original text.

I built it around a small dataset of 220 résumés. The biggest improvement came from fixing how the annotations lined up with the text. For example, an `&amp;` in a résumé took up five characters, but the annotations counted it as one. That was enough to shift every label that followed.

## Quick start

I used Python 3.12 and TensorFlow on a CPU. Run these commands from the project directory on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Train the model

The repository includes the [dataset](ner.json). The first run downloads the pretrained DistilBERT weights and tokenizer from Hugging Face. You'll need to train once before making predictions.

```sh
python train.py --clean --output runs/clean --validation-only
python calibrate.py runs/clean --output runs/clean_best
```

The first command cleans the training data and saves the checkpoint with the best validation F1. The second uses the validation set to choose how to turn token predictions into entities, then evaluates the selected model on the test set. You'll find the model, tokenizer and `scores.json` in `runs/clean_best/`.

If you prefer Jupyter, open [Transformer_NER.ipynb](Transformer_NER.ipynb) in the same environment and run the cells in order. It reuses a completed run if one exists.

### Try it on a résumé

```sh
python infer.py < examples/resume.txt
```

Here's part of the output from the [sample résumé](examples/resume.txt).

```json
[
  { "text": "Alex Morgan", "start": 0, "end": 11, "label": "Name" },
  { "text": "Software Engineer", "start": 12, "end": 29, "label": "Designation" }
]
```

To use your own résumé, replace `examples/resume.txt` with the path to a UTF-8 text file. Keep the line breaks. They help the model tell where a job title or a degree ends. The end position is exclusive, so `text[start:end]` gives you the exact match.

## Results

I tested four models on the same 44 résumés. A prediction counts as correct only when both the entity type and the character boundaries match. The table shows entity-level micro-F1.

| Model | Original annotations | Cleaned annotations |
| --- | ---: | ---: |
| DistilBERT uncased | 56.68% | **60.78%** |
| DeBERTa V3 XSmall | **56.77%** | 59.44% |
| DistilBERT cased, previously trained on CoNLL-2003 | 53.22% | 56.71% |
| DistilBERT cased | 47.99% | 51.18% |

The original test set has 726 entities. Applying the same cleanup rules to a separate copy leaves 704. Compare models within a column. The cleaned annotations haven't been independently reviewed.

I kept uncased DistilBERT as the default. It had the highest F1 on the cleaned annotations and almost tied DeBERTa on the original ones. These are single runs on a small test set, so a gap of a few tenths of a point doesn't tell us much.

[Benchmark commands and model details](BENCHMARKS.md)

## How it works

- **Data cleanup.** The split is fixed before training. After removing duplicate and near-duplicate training résumés, there are 154 for training, 18 for validation and 44 for testing. The original file stays unchanged.
- **Label alignment.** The tokenizer maps each token to character positions in the résumé. BIO tags mark where each entity begins and continues. All 2,438 training spans can be reconstructed from their tags.
- **Long résumés.** The model reads overlapping windows of 256 tokens. The overlap gives it context at the edges, and each token contributes to training and prediction only once.
- **Decoding.** The project compares simple token predictions with Viterbi decoding, which chooses a valid sequence of tags. It also learns where entities tend to start and end from capitalization, punctuation and line breaks.

## Limitations

Names are the easiest field. On the original annotations, the default model scored 96.63% F1 for names, 30.65% for skills and 13.33% for years of experience. Skills often span several lines, and the dataset has few labeled experience examples.

The source labels 252 profile links as email addresses. The cleaned model calls them `Profile URL`. It doesn't extract conventional email addresses.

## Tests and data checks

```sh
python -m unittest -v
python dataset.py
```

The optional data check writes cleaned copies, counts and lists of ambiguous annotations to `runs/data/`. Those files contain résumé text. The entire `runs/` directory is ignored by Git.
