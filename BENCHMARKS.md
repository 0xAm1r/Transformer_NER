# Comparing résumé NER models

Start with the [setup and training steps](README.md#quick-start) to create the default checkpoint in `runs/clean_best/`. Each experiment needs a fresh output directory.

All four models use the same split, a batch size of eight, Adam with a learning rate of 0.00004 and a maximum of eight epochs. Training stops after two epochs without an improvement in validation F1. Each model gets its own tokenizer and the same set of decoding options.

## DeBERTa V3 XSmall

[Microsoft's XSmall model](https://huggingface.co/microsoft/deberta-v3-xsmall) has about 71 million parameters with the résumé classifier, close to the 66 million in the default model.

```sh
hf download microsoft/deberta-v3-xsmall config.json tokenizer_config.json spm.model tf_model.h5 --revision 4b419818330868dff6a60ad3e6b1c730f8b8c0c6 --local-dir .venv/xsmall
python train.py --clean --base .venv/xsmall --output runs/xsmall --validation-only
python calibrate.py runs/xsmall --output runs/xsmall_best
```

## Does prior NER training help?

[The CoNLL-2003 checkpoint](https://huggingface.co/dslim/distilbert-NER) uses a cased vocabulary. To isolate the effect of prior NER training, I compared it with [the matching cased base model](https://huggingface.co/distilbert/distilbert-base-cased). Both runs start with a fresh classifier for the same 21 résumé tags. The initial classifier hashes printed by the two runs should match.

```sh
hf download dslim/distilbert-NER config.json tokenizer_config.json special_tokens_map.json tokenizer.json vocab.txt model.safetensors --revision dfa2838a127384aabb82ed7719e16dab84c42a2a --local-dir .venv/ner_source
hf download distilbert/distilbert-base-cased config.json tokenizer_config.json tokenizer.json vocab.txt model.safetensors --revision 6ea81172465e8b0ad3fddeed32b986cdcdcffcf0 --local-dir .venv/cased_source
python train.py --clean --encoder-only --base .venv/ner_source --output runs/ner_transfer --validation-only
python train.py --clean --encoder-only --base .venv/cased_source --output runs/cased_transfer --validation-only
python calibrate.py runs/ner_transfer --output runs/ner_transfer_best
python calibrate.py runs/cased_transfer --output runs/cased_transfer_best
```

Prior NER training raised the cased model's F1 from 47.99% to 53.22% on the original annotations. The uncased model still scored higher at 56.68%.

## Compare checkpoints

Pass any two or more completed runs to the comparison script.

```sh
python compare_data.py runs/clean_best runs/xsmall_best runs/cased_transfer_best runs/ner_transfer_best
```

The script saves precision, recall and F1 for each entity type in `runs/data/comparison.json`. The original benchmark maps profile links back to the dataset's historical `Email Address` label. The cleaned benchmark uses `Profile URL`.

## Data decisions

The original split had 158 training records. One exact duplicate was merged and three near-duplicates were excluded, including two that resembled a test résumé. The near-duplicate check compares sets of five-word sequences using a Jaccard similarity threshold of 0.70. Each document must have at least 30 distinct sequences.

The cleanup maps HTML-decoded offsets back to the source text. It also removes duplicate annotations and flags missing or unknown labels. A single BIO sequence cannot represent nested entities. Where annotations overlap, the cleaner prioritizes specific fields over broad skills blocks, then prefers longer mentions. This can discard valid skills. Run `python dataset.py` to see the exclusions in `runs/data/train_review.json`.
