# Emotion Classification | Comparative NLP Study

Comparison of classical supervised learning, fine-tuned DistilBERT and prompting-based language models for six-way emotion classification on short English texts. The study uses the [dair-ai/emotion dataset](https://huggingface.co/datasets/dair-ai/emotion).

## Methodology

- Audit duplicates and conflicting labels. Remove cross-split overlap with test-set priority.
- Use fixed train, validation and test splits, compare models using macro-F1 and per-class metrics.
- Select configurations using validation metrics, then evaluate the selected configurations on held-out test data.
- Compare TF-IDF n-grams and class weighting, DistilBERT fine-tuning, and zero-shot/few-shot prompts.

## Recorded test results

| Model | Test examples | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 2,000 | 87.15% | 0.8352 |
| DistilBERT | 2,000 | 93.25% | 0.8845 |
| Llama 3.2 3B Instruct (local) | 2,000 | 54.90% | 0.4680 |
| Llama 3.3 70B Instruct (OpenRouter) | 200 | 55.50% | 0.4882 |
| Gemini 2.5 Flash | 200 | 61.00% | 0.5328 |

The recorded experiments show the strongest performance from fine-tuning DistilBERT. The hosted LLM results use a stratified 200-example subset, so those scores should be interpreted with the evaluation sample in mind.

![DistilBERT confusion matrix](figures/matriz_distilbert_test.png)

## Reproduction

Use Python 3.12 and install dependencies in an activated virtual environment.

```bash
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order from the `notebooks/` folder:

1. `00_datos_eda.ipynb` — downloads the dataset, creates fixed IDs, audits and cleans splits.
2. `01_modelo_clasico.ipynb` — TF-IDF and logistic regression selection and test.
3. `02_finetuning_modelo.ipynb` — fine-tunes and evaluates DistilBERT (GPU recommended).
4. `03_llm_prompting.ipynb` — runs local Llama through Ollama and optional hosted LLM experiments.

For the local LLM, start Ollama and install the model with `ollama pull llama3.2:3b`. Hosted experiments require your own OpenRouter and Gemini API keys entered at runtime. They can incur API charges, so run only the sections you intend to evaluate.

The aggregate results from the original runs are included under `results/`. Dataset copies, model weights, checkpoints and individual prediction exports are generated locally. The original written research report is available in `report/main.tex`, with bibliography and figures for compilation in Overleaf.

**Author:** Gian Lucca Sanza

