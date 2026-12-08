# Jargon Slayer SLM

### Fine-tuning a Small Language Model for Hinglish Textile Order Extraction

## Project Demonstration
[watch the Jargon Slayer SLM Demo](https://drive.google.com/file/d/1AY-9bdp9fg3V8pKGPGhA3VyxAXoPGdOI/view?usp=sharing)

## 1. Project Overview

Small textile distributors often receive customer orders and enquiries through WhatsApp. These messages can contain Hinglish, informal language, abbreviations and spelling mistakes.

This project explores whether a small language model can convert these messages into structured JSON records.

**Example input:**

`bhai 500m poly cotton blue chahiye kal tak, rate kya hai?`

The model is expected to extract relevant information such as fabric, quantity, unit, colour and business intent.

## 2. Research Question

Can a small language model, fine-tuned using LoRA, reliably convert noisy Hinglish textile business messages into structured JSON records?

## 3. Model Details

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Fine-tuning method: LoRA
- Quantization: 4-bit NF4
- Training hardware: Google Colab Tesla T4 GPU
- Training epochs: 3
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05

The fine-tuning process updates a small set of adapter parameters rather than the entire base model.

## 4. Dataset

A dataset of 200 synthetic Hinglish textile business messages was created.

| Dataset portion | Number of messages |
|---|---:|
| Manually labelled training examples | 30 |
| Synthetic-labelled training examples | 150 |
| Held-out test examples | 20 |
| Total | 200 |

The messages cover five business intents:

- `place_order`
- `price_check`
- `stock_check`
- `delivery_status`
- `cancel_order`

The test examples were kept separate from training, with template families separated between the training and test splits.

## 5. JSON Output Schema

Each prediction contains six fields:

| Field | Expected type |
|---|---|
| item | String or null |
| quantity | Number or null |
| unit | String or null |
| color | String or null |
| intent | String |
| delivery_date | String or null |

Missing information is represented using `null`. The model is instructed not to guess missing values.

## 6. Evaluation Results

Both models were evaluated on the same 20 held-out examples using the same prompt and greedy decoding settings.

| Model | Correct predictions | Exact-match accuracy |
|---|---:|---:|
| Base model | 10/20 | 50% |
| LoRA-adapted model | 20/20 | 100% |

The adapted model achieved a 50-percentage-point improvement over the base model on this test set.

### Additional Exploratory Tests

Five additional messages were tested using the adapted model. All five produced outputs matching the information present in their respective inputs.

These exploratory tests are separate from the official 20-example evaluation.

## 7. Failure Analysis

One base-model failure involved the message:

`order dispatch hua kya?`

Expected output:

`"delivery_date": null`

Actual base-model output:

`"delivery_date": "tomorrow"`

The model invented a delivery date that was not present in the message.

Other observed base-model errors included assuming a unit when none was specified and incorrectly identifying a fabric name.

These examples highlight the importance of following the missing-field rule and avoiding unsupported assumptions.

## 8. Limitations

This experiment has several limitations:

- The official test set contains only 20 examples.
- The dataset is synthetic rather than collected from real WhatsApp conversations.
- Unit variation is limited, with the generated quantity examples primarily using meters.
- Delivery-date extraction has not been comprehensively evaluated.
- The additional five examples are exploratory and are not part of the official benchmark.

Therefore, the 100% test accuracy should not be interpreted as proof of real-world reliability.

Testing on a larger and more diverse dataset, including real-world messages, would be necessary before deployment.

## 9. Repository Structure

```text
Jargon-Slayer-SLM/
│
├── Jargon_Slayer_SLM.ipynb
├── README.md
│
└── Jargon_Slayer_SLM/
    ├── predict.py
    ├── requirements.txt
    ├── jargon_slayer_adapter/
    ├── data/
    │   ├── manual_training_annotations.csv
    │   ├── synthetic_training_annotations.csv
    │   ├── test_annotations.csv
    │   ├── train.jsonl
    │   └── test.jsonl
    │
    └── results/
        ├── base_model_results.csv
        ├── adapted_model_results.csv
        └── evaluation_summary.csv
```

## 10. Running the Model

Install the dependencies:

```bash
pip install -r Jargon_Slayer_SLM/requirements.txt
```

Run the inference script:

```bash
python Jargon_Slayer_SLM/predict.py --message "bhai 300 meter red cotton chahiye, kal deliver kar sakte ho?"
```

The script loads the base model and saved LoRA adapter to generate a JSON prediction.

A compatible environment with sufficient memory and the required quantization support is recommended.

## 11. Research and Experimentation Notes

During implementation, an initial training attempt encountered a BFloat16 gradient-scaling compatibility error. The training configuration was adjusted to disable mixed-precision training, and trainable adapter parameters were converted to FP32. Training then completed successfully.

The experiment used a 4-bit quantized base model with LoRA adapters to reduce the number of trainable parameters and memory requirements.

## 12. AI Assistance Disclosure

ChatGPT was used to assist with code scaffolding, debugging, explanations and documentation.

The project involved independent decisions regarding dataset construction, schema definition, data splitting, training configuration and evaluation. Training and evaluation outputs were checked during implementation.

---

**Project:** Jargon Slayer SLM  
**Base checkpoint:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Fine-tuning approach:** LoRA
