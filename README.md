# Support Ticket Router

A LoRA fine-tune of [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) that reads a customer support ticket and returns which team should handle it and at what priority level.

```
Ticket: My reset code never arrives and I cannot sign in.

ROUTE: ID-OPS
LEVEL: L1
```

## Routing scheme

| Route | Handles | Example |
|---|---|---|
| `ID-OPS` | Sign-in, passwords, MFA, account access | "I am locked out." |
| `REV-OPS` | Charges, refunds, invoices, payment methods | "I was charged twice." |
| `APP-OPS` | Crashes, errors, performance, product settings | "Uploads fail for our whole team." |
| `GTM` | Pricing, plans, demos, purchases | "Can I see a demo?" |

`L1` is for urgent or blocking issues (including suspicious account activity, billing errors and purchase deadlines). `L2` is for routine questions and requests.

## Results

Evaluated on 12 tickets that were not used for training:

| Metric | Base model | Fine-tuned |
|---|---|---|
| Valid output format | 0/12 | 12/12 |
| Exact match (route and level) | 0/12 | 11/12 |

The one miss: "Is there a dark mode?" was routed to `ID-OPS` instead of `APP-OPS`.

## Training setup

| Setting | Value |
|---|---|
| Training examples | 24 (6 per route, split evenly between L1 and L2) |
| LoRA | r=16, alpha=32, dropout=0.05, all linear layers |
| Steps / batch size | 200 / 4 |
| Learning rate | 5e-4 |
| Max sequence length | 128 |
| Seed | 42 |

## Getting started

Install the dependencies:

```bash
pip install torch trl==1.20.0 transformers==5.27.1 peft==0.22.0 datasets==5.2.0 gradio==6.34.0 huggingface-hub==2.8.0
```

Train, then evaluate:

```bash
python support_router.py train
python support_router.py evaluate
```

| Command | What it does |
|---|---|
| `baseline` | Runs the untuned model on one test ticket |
| `train` | Trains the adapter and saves it to `support-router-lora/` |
| `test-training` | Checks the adapter against the training examples |
| `evaluate` | Compares base and fine-tuned models, saving `evaluation_results.json` |
| `publish` | Uploads the adapter to a public Hugging Face model repo |

`publish` requires a Hugging Face login with write access (`hf auth login`).

## Demo app

`app.py` provides a Gradio interface for trying your own tickets. It loads the published adapter named in `repo_id.txt`, so run `publish` first.

```bash
python app.py
```

It creates a temporary public share link, so don't enter real customer data.

## Limitations

This is a learning project, not a production router.

- The training and test sets are very small, so the scores will not predict performance on real tickets.
- The model always picks one of the four routes, even for unrelated or ambiguous messages, and gives no confidence score.
- The tickets are short, single-issue English sentences.

## Built with

Python, Transformers, PEFT, TRL, Datasets, Gradio and Google Colab.