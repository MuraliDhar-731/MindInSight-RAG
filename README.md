# MedInSight-RAG

**Biomedical retrieval and evidence-grounded question answering · Research / educational software**

This repository contains the original application implementation of MedInSight-RAG together with a new, self-contained offline demonstration. The original comparative research project is credited to **Muralidhar Kolimali, Sunaina Makkena and Spandana Dammanagari**, University of New Haven (2025). See the [companion research repository](https://github.com/MuraliDhar-731/MindInSight) for the original notebook, presentation, working guide, and reported results.

The offline demo was added to make the workflow immediately reproducible without downloading datasets or models. It does not reproduce the original model study or claim new clinical performance.

## Quick start: runnable offline demo

Requirements: Python 3.10 or newer; no dependencies, account, API key, network access, GPU or patient data.

From the repository root:

```bash
python medinsight_demo.py ask "What does RNA polymerase synthesize during transcription?"
python medinsight_demo.py evaluate --k 3
python -m unittest -v test_medinsight_demo
```

The first command returns JSON with the query, ranked fixture passages, similarity scores, an extractive answer and evidence ID. The second evaluates seven simple biology questions plus one unrelated question. Unknown or weakly matched queries abstain rather than generating an unsupported answer.

### Demo architecture

```
Synthetic educational passages -> TF-IDF cosine index -> ranked evidence
         query ------------------------------------------> |
                              quote or abstain <- threshold check
                              fixture evaluation -> JSON metrics
```

The fixed dataset is embedded in `medinsight_demo.py`. All passage text is synthetic educational material, not PubMed articles or patient records. The fixed evaluation reports:

- Recall@k: fraction of answerable fixture queries retrieving the expected passage in the top k.
- Mean reciprocal rank@k: mean of reciprocal expected-passage ranks, zero for missed passages.
- Citation accuracy: fraction selecting the expected passage ID (including correct abstention for unknown).
- Exact evidence consistency: whether a quote exactly matches its selected evidence or abstention contains no citation.
- Unknown-query abstention rate: fraction of unknown fixture questions not answered.

These are transparent smoke tests of this tiny fixture, **not clinical accuracy, hallucination rates, or measured generalization**. Similarity scores are not probabilities.

## Original application: optional model-backed workflow

The preserved application files use the following architecture:

- `data/load_data.py`: fetch and serialize the PubMedQA labeled dataset (the existing JSON contains 1,000 records).
- `embeddings/build_index.py`: biomedical sentence embeddings (`pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb`) and normalized FAISS inner-product retrieval.
- `retrieval/retriever.py`: dense retrieval.
- `retrieval/reranker.py`: cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- `generation/generator.py`: original Python generator module loads FLAN-T5 base; its current response function is extractive (it selects retrieved study context rather than invoking model generation). The label-agreement heuristic is not calibrated clinical confidence.
- `pipeline/rag_pipeline.py`: orchestration.
- `interface/app.py`: original Gradio interface. `api/main.py` is an original empty placeholder, not an implemented API.

To try the original research application in a separate environment (internet/model downloads required, significantly larger memory and disk usage; versions in the original requirements are unpinned):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt sentencepiece
# Optional: re-fetch the public dataset, subject to its terms
# python -m data.load_data
# Rebuild the FAISS index and companion metadata locally from data/pubmedqa.json
python -m embeddings.build_index
python -m pipeline.rag_pipeline
# Start Gradio locally only (avoids the research script's default share=True)
python -c "from interface.app import demo; demo.launch(server_name='127.0.0.1', share=False)"
```

Do not deserialize `faiss_index/chunks.pkl` or any pickle from an untrusted source: pickle deserialization can execute code. Rebuild your own local index as above, using data whose provenance and usage terms you have checked. Do not publish private keys, real patient data, or model caches. The original application path has not been independently executed as part of the offline demonstration validation; model and package compatibility may require environment-specific adjustments.

## Original model comparison and reproducibility

The companion [MindInSight repository](https://github.com/MuraliDhar-731/MindInSight) contains the original Colab-exported `biomed_rag_notebook.py`. Its notebook-style `!pip` commands must run in Colab/Jupyter cells, not directly in a normal Python interpreter. The original workflow loads PubMedQA, creates BioBERT embeddings with `dmis-lab/biobert-base-cased-v1.1`, indexes them with FAISS L2 search, compares BioGPT, FLAN-T5 and Phi-2, and scores answers using BERTScore and a FLAN-T5 grader.

The companion README's historical results are preserved. They were not re-measured here. The notebook shown uses ten queries, retrieved passages as similarity references, and a grader-model heuristic. It does not establish held-out clinical validity or an independently calibrated factuality assessment; an exact replication would require pinned model revisions and dependencies, explicit dataset splits, saved run outputs, and the original evaluation protocol.

## Verification

The offline demo has automated tests for deterministic ranking, evidence citation consistency, abstention, input validation, fixture metrics and the CLI. Run the commands above independently to verify; no network is required.

## Safety and use limitations

This is research/educational software, not a medical device. It should not be used for diagnosis, treatment selection, or personal health advice. A high retrieval score or agreement between retrieved labels does not establish correctness. No clinical data should be entered in the demonstration.

Original research credits are preserved; the added runnable offline baseline is a separate engineering demonstration and should not be represented as original research performance.
