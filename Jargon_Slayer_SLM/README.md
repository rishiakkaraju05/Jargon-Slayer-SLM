
%%writefile Jargon_Slayer_SLM/README.md

# Jargon Slayer SLM
### Turning Informal Hinglish Business Messages into Structured JSON

## 1. About the Project

In many small businesses, customers communicate through WhatsApp. Their messages are often informal, contain spelling mistakes, mix English with Hindi, and do not always follow a fixed format.

For this project, I wanted to explore whether a small language model could understand these messages and convert the important information into a structured JSON format.

I chose a textile distribution business as the example.

For instance, a customer might send:

> bhai 500m poly cotton blue chahiye kal tak, rate kya hai?

Instead of manually reading the message and entering the details, the model should identify the fabric, quantity, colour and purpose of the message.

The main question I explored was:

**Can a small language model reliably extract useful business information from noisy Hinglish messages?**

## 2. Dataset Preparation

I created a dataset containing 200 synthetic messages based on common conversations between textile customers and distributors.

I included different ways of expressing orders, price enquiries, stock enquiries, delivery questions and cancellation requests. I also introduced informal language, abbreviations and spelling variations to make the messages less uniform.

The dataset was divided as follows:

| Dataset | Number of messages |
|---|---:|
| Manually labelled training examples | 30 |
| Synthetic-labelled training examples | 150 |
| Held-out test examples | 20 |
| **Total** | **200** |

I used five business intents:

- `place_order`
- `price_check`
- `stock_check`
- `delivery_status`
- `cancel_order`

I also kept messages belonging to the same template family within a single split. This was intended to reduce the possibility of the model simply memorising message templates from the training data.

### Limitations of the dataset

There are a few limitations worth mentioning:

- The messages are synthetic and do not come from actual customer conversations.
- Most quantity examples use meters.
- Kilogram and roll variations are not sufficiently represented.
- The test data does not meaningfully test delivery-date extraction.
- The test set contains only 20 messages, so it is too small to establish real-world reliability.

These limitations are important when interpreting the final accuracy.

## 3. JSON Structure

I decided to use six fields for every extracted record.

| Field | Expected value |
|---|---|
| `item` | Fabric name or null |
| `quantity` | Number or null |
| `unit` | Unit of measurement or null |
| `color` | Colour or null |
| `intent` | Business intent |
| `delivery_date` | Requested date or null |

If a customer does not mention a particular detail, the model should return `null` instead of making an assumption.

For example, if someone only asks for the price of silk, the model should not invent a quantity or colour.

## 4. Model Selection and Fine-tuning

I selected **Qwen2.5-1.5B-Instruct** as the base model.

I wanted to experiment with a relatively small model that could be fine-tuned using the free GPU available in Google Colab.

For fine-tuning, I used LoRA with 4-bit quantization. This allowed me to train adapter weights without updating all the parameters of the original model.

The main training settings were:

| Parameter | Configuration |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct |
| Fine-tuning method | LoRA |
| Quantization | 4-bit NF4 |
| Epochs | 3 |
| Learning rate | 0.0002 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Training examples | 180 |

The final training loss was **0.3538**, and the mean token accuracy was **98.31%**.

Training took approximately 6 minutes and 14 seconds on the Google Colab Tesla T4 GPU.

## 5. Hardware and Software

I used Google Colab for the experiment rather than relying on my local computer.

**Hardware**
- GPU: NVIDIA Tesla T4
- Reported GPU memory: 14.56 GB

**Software and libraries**
- Python 3.13
- PyTorch 2.14.1
- Transformers
- PEFT
- TRL 1.19.0
- BitsAndBytes
- Hugging Face Datasets
- Pandas

## 6. Experimentation and Problems Encountered

The experiment was not completely straightforward. I encountered a few issues while setting up the training process.

### Issue 1: Training configuration compatibility

My initial trainer configuration produced an error because some arguments were not supported by the installed version of TRL.

I checked the available configuration parameters and adjusted the trainer setup to match the installed version.

### Issue 2: Mixed-precision training error

During the first training attempt, PyTorch produced a BFloat16 gradient-scaling error.

I changed the trainer configuration to disable FP16 and BF16 training precision and ensured the trainable adapter parameters were in FP32.

After making this adjustment, I restarted the trainer and the training process completed successfully.

### Final training run

The model completed all three epochs and 69 training steps.

The final training loss was 0.3538. The decreasing loss showed that the model was learning the training examples, but I did not use training loss alone to judge whether the experiment was successful.

I wanted to see how the model performed on messages it had not been trained on.

## 7. Evaluation

I compared two versions of the model:

1. The original Qwen2.5-1.5B-Instruct model.
2. The same model after LoRA fine-tuning.

Both models received the same 20 held-out test messages. I also kept the system prompt and generation settings identical.

For evaluation, I used exact-match accuracy.

A prediction was considered correct only when all six fields matched the expected JSON record. Incorrect values, missing fields or invalid JSON resulted in an incorrect record.

The results were:

| Model | Correct predictions | Test messages | Accuracy |
|---|---:|---:|---:|
| Base Qwen2.5-1.5B | 10 | 20 | 50% |
| Qwen2.5-1.5B with LoRA | 20 | 20 | 100% |

The fine-tuned model performed better on this particular test set, improving exact-match accuracy by 50 percentage points.

I also tested the saved adapter separately using a new message:

**Input:**

> bhai 300 meter red cotton chahiye, kal deliver kar sakte ho?

**Model output:**

```json
{
  "item": "cotton",
  "quantity": 300,
  "unit": "meter",
  "color": "red",
  "intent": "place_order",
  "delivery_date": "tomorrow"
}
