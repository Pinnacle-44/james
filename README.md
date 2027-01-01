# James

James is a byte-level transformer language model implemented from scratch. No pretrained weights and no pretrained tokenizer are used.

## Specifications

- Parameters: approximately 1.9 million
- Vocabulary: 256 byte values
- Architecture: nanoGPT-style transformer
- Initialization: fixed seed (4401)
- Corpus: 24 public-domain books, read in full (Project Gutenberg texts, license headers removed). Contents and hashes: `data/corpus-manifest.json`
- Training steps: 1,182,060 as of December 25, 2026.
- Evaluation: an examination is administered every 5,000 steps (`school/exam.py`); results are recorded in `school/record.jsonl`. Remedial material is generated for failed topics (`school/make_remedial.py`).

## Contents

- `code/train.py` — Training program: corpus loading, model definition, training loop, checkpointing, status output.
- `code/build_corpus.py` — Corpus construction from the 24 source texts.
- `code/feed_eric.py` — Supplementary training input: texts written by Eric Morocco, supplied verbatim as a fixed proportion of each training batch.
- `chat/` — Inference interface, validated token-exact against the trainer.
- `school/` — Examination program, remedial generator, seminar prompts, and the examination record.
- `FORMATION.md` — Training protocol document, written before training began (November 13, 2026).
- `status/` — Genesis record (seed, configuration, corpus hash, initial-weights hash) and an early status snapshot with sample output.
- `data/` — Corpus manifest and nursery-stage manifest.

This repository is a snapshot of the working files, published December 2026.
