# Clinical Note De-Identification & Automated Medical Coding

An end-to-end healthcare NLP pipeline built on the public MTSamples dataset: it masks identifiers in a clinical note, predicts the medical specialty, extracts medical entities, suggests ICD-10 codes, writes a structured JSON summary with an LLM, and serves everything through a FastAPI endpoint.

> **Portfolio / learning project.** Not validated for clinical use. ICD-10 output is decision support for a human coder, not automatic coding.

## Pipeline

| Stage | Method | Notebook |
|---|---|---|
| Cleaning and section parsing | regex on ALL-CAPS headers | 1 |
| De-identification | rules + `obi/deid_bert_i2b2` (ClinicalBERT, i2b2 2014) | 1, 2 |
| Specialty classification | fine-tuned `Bio_ClinicalBERT` vs TF-IDF baseline | 2 |
| Entity extraction | `d4data/biomedical-ner-all` + post-processing | 3 |
| ICD-10 coding | SapBERT embeddings + similarity search over ICD-10-CM | 3 |
| Structured summary | `Qwen2.5-3B-Instruct` + schema + grounding check | 4 |
| Serving | FastAPI (`/health`, `/analyze`) | 4 |

## Key results (all on MTSamples, single runs)

**De-identification**: share of injected synthetic identifiers removed (100 notes). Real-world recall is likely lower, since the injected text is cleanly formatted; false positives were not measured.

| | Rules only | Clinical model |
|---|---|---|
| Name | 0% | 100% |
| City | 0% | 100% |
| Date / Phone / Hospital | 100% | 100% |

A general-purpose spaCy NER model was also tried and rejected: it changed 94% of notes (4,664 of 4,966) and labelled terms like `anesthesia`, `C4-C5` and drug names as places or people.

**Specialty classification** (18 specialties, 3,779 notes; 567 test notes):

| Model | Top-1 accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.422 | 0.463 |
| ClinicalBERT | 0.483 | 0.543 |

ClinicalBERT top-3 accuracy is 0.949, and top-1 accuracy excluding `Surgery` is 0.656. `Surgery` has recall of only 0.06: it is a generic label for operative reports and its notes are spread over many organ-specific classes.

**LLM summaries** (10 notes, manual review): 10/10 valid JSON. With a rephrasing prompt, 5 of 10 summaries contained at least one item not supported by the note text (including one invented drug name); with an extractive prompt, 3 of 10, of which none was a confirmed hallucination after review. Unsupported medications are removed from the output.

**ICD-10 coding:** no gold codes exist in MTSamples, so accuracy was **not measured**; suggestions were inspected by hand. Known issues: suggestions can be more specific than the note supports (`E11.65` instead of `E11.9`), and a negation filter (tested on 23 handwritten sentences and reviewed on 2 real notes) does not handle hedged statements or family history.

## Limitations

- MTSamples contains sample transcriptions, not real hospital records, and has no PHI or ICD annotations.
- Entity extraction is noisy (multi-word symptoms are split, labels are unstable).
- Small evaluation samples for the LLM (10 notes) and for end-to-end behaviour (2 real notes).
- The API runs in a notebook session only; no authentication, no concurrency, no compliance review.
- Model licences differ (e.g. `qwen-research` for Qwen2.5-3B); check them before any commercial use.

## How to run (Google Colab, T4 GPU)

Run the notebooks in order; Notebooks 2 and 3 save artifacts to `MyDrive/clinical-nlp/` on Google Drive, which Notebook 4 loads.

1. `01_data_cleaning_and_rule_based_deid.ipynb`, produces `mtsamples_clean.csv`
2. `02_deid_model_and_classification.ipynb`, saves the fine-tuned model to Drive
3. `03_entity_extraction_and_icd10_coding.ipynb`, saves the ICD-10 catalogue and embeddings
4. `04_llm_structured_output_and_api.ipynb`, full pipeline and API

Download `mtsamples.csv` from [Kaggle](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions) (not included in this repo; check its licence on that page).

## Repository layout

```
├── README.md
├── requirements.txt
├── notebooks/   (the four notebooks)
└── .gitignore   (data/, model weights)
```

Nourhan Makhlouf.

LinkedIn   :  www.linkedin.com/in/nourhan-makhlouf-60470226b
GitHub     :  https://github.com/Nourhan-Makhlouf
