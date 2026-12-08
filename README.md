# Jargon Slayer SLM

### Fine-tuning a Small Language Model for Hinglish Textile Order Extraction

## Project Demonstration
[watch the Jargon Slayer SLM Demo](https://drive.google.com/file/d/1AY-9bdp9fg3V8pKGPGhA3VyxAXoPGdOI/view?usp=sharing)


## 1. About the Project

In many textile businesses, customers place orders and ask for prices through WhatsApp. These messages are often informal and may contain a mixture of Hindi and English, commonly known as Hinglish. They can also include spelling mistakes, shortened words, and incomplete information.

For a person, understanding these messages is usually straightforward. However, converting them into structured business records can be difficult for an automated system.

This project explores whether a small language model can understand these messages and convert them into a consistent JSON format.

I used **Qwen2.5-1.5B-Instruct** as the base model and fine-tuned it using LoRA. The goal was to improve its ability to identify textile details and customer intent without having to train the entire model.

The project is called **Jargon Slayer SLM** because it focuses on making informal business language easier for a machine to understand.

## 2. Research Question

Can a small language model convert noisy Hinglish WhatsApp messages from textile customers into reliable, structured JSON records?

For example, consider this message:

> bhai 500m poly cotton blue chahiye kal tak, rate kya hai?

The model should understand the important information and return a structured response instead of simply repeating the message.

The project focuses on extracting six fields:

| Field | Expected type | Description |
|---|---|---|
| `item` | String or null | Fabric name |
| `quantity` | Number or null | Requested quantity |
| `unit` | String or null | Unit of measurement |
| `color` | String or null | Fabric colour |
| `intent` | String | Customer's purpose |
| `delivery_date` | String or null | Requested delivery date |

The model uses `null` when information is not present. It should not invent missing details.

The five supported intents are:

- `place_order`
- `price_check`
- `stock_check`
- `delivery_status`
- `cancel_order`

## 3. Model and Training Details

### Base Model

- **Model:** Qwen/Qwen2.5-1.5B-Instruct
- **Model size:** Approximately 1.5 billion parameters
- **Source:** [Hugging Face Model Card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Licence:** Apache-2.0, as listed on the model card.

I selected this model because it is relatively small, instruction-tuned, and suitable for experimentation on a free Google Colab GPU.

### Fine-tuning Approach

I used **LoRA (Low-Rank Adaptation)** instead of updating all the model parameters.

The model was loaded using 4-bit NF4 quantization to reduce GPU memory usage. LoRA was then applied to selected attention and feed-forward projection layers.

Training configuration:

| Setting | Value |
|---|---|
| Fine-tuning method | LoRA |
| Quantization | 4-bit NF4 |
| Compute precision | FP16 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Epochs | 3 |
| Training steps | 69 |
| Trainable parameters | 9,232,384 |
| Trainable parameter percentage | Approximately 0.59% |
| Training GPU | NVIDIA Tesla T4 |
| GPU memory | Approximately 14.56 GB |

The LoRA adapter was trained on selected modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.

Only a small portion of the model's parameters was made trainable. This helped keep the training process manageable on the available hardware.

## 4. Dataset Preparation

Since real customer WhatsApp conversations were not available, I created a synthetic dataset for the experiment.

The dataset contains **200 messages** covering five different business intents.

The messages were generated using 35 message templates, with seven templates for each intent. Different fabric names, colours, quantities, and spelling variations were used to create message variations.

Some examples of the types of messages included:

- `bhai 500m cotton blue chahiye`
- `silk ka rate kya hai?`
- `black denim stock mein available hai kya?`
- `mera order dispatch hua kya?`
- `bhai order cancel kar do`

I also introduced simple spelling variations and informal language, such as:

- `please` → `plz`
- `available` → `availble`
- `price` → `prce`
- `chahiye` → `chaiye`
- `batao` → `btao`

This was intended to make the dataset a little closer to the kind of informal messages a textile business might receive.

### Dataset Split

The 200 messages were divided as follows:

| Dataset portion | Number of messages | Label source |
|---|---:|---|
| Training | 30 | Manually labelled |
| Training | 150 | Synthetic labels generated using extraction rules |
| Testing | 20 | Reserved unseen test examples |
| **Total** | **200** | |

The 20 test messages were kept separate from training. I also checked that the same message template families were not shared between the training and test sets.

This was important because I wanted to evaluate the model on messages from templates it had not seen during training, rather than simply testing it on familiar examples.

The 30 manually labelled examples provided human-labelled training data. The other 150 training labels were generated programmatically using extraction rules based on the message templates and available information.

### Dataset Limitations

The dataset is synthetic and relatively small. Most quantity examples use meters, and the experiment does not provide broad coverage of kg and roll measurements.

Delivery-date extraction is also not meaningfully tested because the dataset does not contain a sufficient variety of delivery-date expressions.

These limitations are considered when interpreting the final results.

## 5. Training Process

The training process was carried out in Google Colab using an NVIDIA Tesla T4 GPU.

The main steps were:

1. Generated the 200 synthetic messages.
2. Prepared the JSON schema and extraction rules.
3. Manually labelled 30 training examples.
4. Generated labels for the remaining 150 training examples using extraction rules.
5. Reserved 20 unseen examples for testing.
6. Loaded Qwen2.5-1.5B-Instruct using 4-bit NF4 quantization.
7. Applied LoRA to selected model layers.
8. Fine-tuned the model for three epochs.
9. Saved the trained LoRA adapter.
10. Compared the original model and fine-tuned model using the same test examples.

### Training Issue and Adjustment

During the first training attempt, I encountered a PyTorch error related to BFloat16 gradient scaling:

`NotImplementedError: _amp_foreach_non_finite_check_and_unscale_cuda not implemented for BFloat16`

The training process could not continue with the initial precision configuration.

I investigated the issue and adjusted the training configuration by disabling both FP16 and BF16 trainer settings and converting the trainable adapter parameters to FP32.

After making this adjustment, training completed successfully.

The final training run completed:

- 3 epochs
- 69 training steps
- Approximately 6 minutes and 14 seconds
- Final training loss: 0.3538

This was one of the main adjustments made during experimentation.

## 6. Evaluation Method

I evaluated both the original base model and the fine-tuned model using the same 20 unseen test messages.

Both models used the same system prompt and decoding settings:

- Greedy decoding (`do_sample=False`)
- Maximum new tokens: 150
- Same JSON schema
- Same test examples

The evaluation used **exact match accuracy**.

A prediction was considered correct only when all six JSON fields matched the expected record. Incorrect values, missing fields, invalid JSON, or incorrect data types resulted in a failed record. JSON key order and spacing did not affect the result.

The formula used was:

`Accuracy = (Number of fully correct records / Total test records) × 100`

## 7. Results

The results from the 20 test examples were:

| Model | Correct records | Total records | Accuracy |
|---|---:|---:|---:|
| Base Qwen2.5-1.5B-Instruct | 10 | 20 | 50% |
| Fine-tuned Qwen2.5-1.5B-Instruct | 20 | 20 | 100% |

The fine-tuned model improved the exact-match score by **50 percentage points** on this test set.

The result suggests that fine-tuning helped the model follow the required extraction schema more consistently for the types of messages included in this experiment.

The complete predictions and evaluation summary are included in the `results` folder so that the comparison can be checked.

### Additional Testing

Apart from the official 20-message evaluation, I also tried five additional messages to see how the fine-tuned model handled new inputs.

The model correctly extracted the expected information in all five exploratory examples.

These additional examples were not included in the official benchmark score. They are supplementary observations, not a replacement for a larger independent test set.

## 8. Failure Analysis

One useful part of the experiment was examining where the base model made mistakes.

For example, consider this message:

> order dispatch hua kya?

The expected output had `delivery_date` set to `null`, because the customer was only asking about the order's dispatch status.

However, the base model generated:

`"delivery_date": "tomorrow"`

This was an incorrect assumption. The customer had not mentioned any delivery date.

The fine-tuned model followed the missing-field rule more consistently and returned `null` when the information was unavailable.

Other errors from the base model included:

- Assuming a unit such as `kg` when the customer had not specified one.
- Extracting an incorrect fabric name such as `fabric` instead of the actual item.
- Producing an incorrect quantity from a message containing a quantity and unit.
- Adding a delivery date that was not mentioned by the customer.

These examples helped identify why following a strict schema and avoiding assumptions are important for business message extraction.

## 9. Limitations and Future Improvements

Although the fine-tuned model achieved 100% exact match accuracy on the 20 test examples, this should not be interpreted as 100% real-world accuracy.

There are several limitations to this experiment:

1. **Small test set:** The official evaluation contains only 20 messages.
2. **Synthetic data:** The messages were generated from templates rather than collected from real textile customers.
3. **Limited unit coverage:** Most quantity examples use meters. More kg and roll examples are needed.
4. **Limited date coverage:** Delivery-date extraction was not meaningfully evaluated.
5. **Limited language variation:** Real WhatsApp messages may contain more spelling mistakes, abbreviations, regional expressions, and incomplete sentences.
6. **Business context:** The model has not yet been tested in a real textile ordering workflow.

If I continue this project, I would focus on collecting more diverse examples, expanding the dataset with different units and date expressions, and evaluating the model on a larger set of real-world or independently written messages.

I would also test how well the model handles messages containing multiple requests or missing information.

## 10. Repository Structure

The repository is organised as follows:

```text
Jargon-Slayer-SLM/
│
├── README.md
├── Jargon_Slayer_Evaluation_Report.pdf
├── Jargon_Slayer_SLM.ipynb
│
└── Jargon_Slayer_SLM/
    │
    ├── README.md
    ├── predict.py
    ├── requirements.txt
    │
    ├── data/
    │   ├── synthetic_messages.csv
    │   ├── manual_training_annotations.csv
    │   └── ...
    │
    ├── results/
    │   ├── base_model_results.csv
    │   ├── adapted_model_results.csv
    │   └── evaluation_summary.csv
    │
    └── jargon_slayer_adapter/
        ├── adapter_config.json
        └── adapter_model.safetensors
```

The training notebook contains the dataset preparation, model loading, fine-tuning, and evaluation workflow.

The adapter folder contains the trained LoRA weights and configuration. The results folder contains the predictions and evaluation files used for the comparison.

## 11. Running the Project

The project uses Python and the Hugging Face ecosystem.

### Requirements

- Python
- PyTorch
- Transformers
- PEFT
- Accelerate
- BitsAndBytes

The dependencies are listed in `requirements.txt`.

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Inference

The `predict.py` script is provided for running the fine-tuned model on a new message.

For example:

```bash
python predict.py
```

The script loads the base model and the saved LoRA adapter, accepts a message, and generates a structured JSON response.

A CUDA-compatible GPU is recommended because the base model is loaded using 4-bit quantization.

For the complete training and evaluation workflow, refer to `Jargon_Slayer_SLM.ipynb`.

## 12. Research and Experimentation Log

This section records the main decisions and adjustments made during the experiment.

### Hardware and Software

The experiment was carried out using Google Colab with an NVIDIA Tesla T4 GPU.

The environment used Python 3.13 and PyTorch 2.14.1+cu130. The main libraries included Transformers, Datasets, PEFT, TRL, Accelerate, and BitsAndBytes.

### Dataset Decisions

I chose to generate synthetic textile-related messages because real customer conversations were not available for the experiment.

I created 35 templates across five business intents and introduced simple spelling variations to represent informal WhatsApp communication.

I used a combination of manually labelled examples and programmatically generated labels for the training set.

One important decision was to keep the 20 test examples separate by template family. This reduced the possibility of evaluating the model on messages that were simply variations of training templates.

### Model and Fine-tuning Decisions

I selected Qwen2.5-1.5B-Instruct because it is a relatively small instruction-tuned model that could be experimented with using the available Colab GPU.

I chose LoRA rather than full fine-tuning to reduce the number of trainable parameters and make the experiment more manageable.

I also used 4-bit NF4 quantization to reduce memory requirements.

The final LoRA configuration trained approximately 0.59% of the model's total parameters.

### Failed Run and Adjustment

The first training attempt failed because of a BFloat16 gradient-scaling issue.

Instead of changing the entire model or moving to a different checkpoint, I adjusted the precision configuration and converted the trainable adapter parameters to FP32.

This allowed the training process to complete successfully.

### Evaluation and Observations

The base model achieved 50% exact match accuracy, while the fine-tuned model achieved 100% on the same 20 test examples.

I also inspected the incorrect base-model predictions to understand the errors instead of relying only on the final accuracy score.

The most noticeable issue was the base model sometimes filling in information that the customer had never provided.

The fine-tuned model handled these examples more consistently.

The raw predictions are available in:

- `results/base_model_results.csv`
- `results/adapted_model_results.csv`
- `results/evaluation_summary.csv`

These files make it possible to inspect the individual predictions and reproduce the reported comparison.

## 13. AI Assistance Disclosure

I used ChatGPT as an AI assistant during the development of this project.

It helped with understanding the fine-tuning workflow, generating and debugging parts of the training boilerplate, explaining errors, and improving the project documentation.

However, I made the main project decisions, including the research question, JSON schema, dataset structure, train-test separation, LoRA configuration, and evaluation approach.

I also examined the model
