import argparse
import gc
import json
import re
from pathlib import Path

from datasets import Dataset
from huggingface_hub import create_repo, upload_folder, whoami
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
ADAPTER_DIR = "support-router-lora"
HUB_REPO_NAME = "smollm2-support-router-lora"
REPO_ID_FILE = "repo_id.txt"
EVALUATION_FILE = "evaluation_results.json"
TASK_PREFIX = "Route this support ticket using the internal routing schema.\n\nTicket: "
SCHEMA_PATTERN = re.compile(
    r"ROUTE: (ID-OPS|REV-OPS|APP-OPS|GTM)\nLEVEL: (L1|L2)"
)


def prompt_messages(ticket):
    return [{"role": "user", "content": TASK_PREFIX + ticket}]



def training_example(ticket, route, level):
  return {
      "prompt": prompt_messages(ticket),
      "completion": [
          {"role": "assistant", "content": f"ROUTE: {route}\nLEVEL: {level}"}
      ]
  }


TRAINING_RECORDS = [
    training_example("I am locked out and the password reset email never arrives.", "ID-OPS", "L1"),
    training_example("My authenticator phone was lost and I cannot pass MFA.", "ID-OPS", "L1"),
    training_example("There is a login from a country I have never visited.", "ID-OPS", "L1"),
    training_example("Please change the email address on my account.", "ID-OPS", "L2"),
    training_example("How do I update my password while I am signed in?", "ID-OPS", "L2"),
    training_example("I want to add a second administrator to our account.", "ID-OPS", "L2"),
    training_example("I was charged twice for the same monthly subscription.", "REV-OPS", "L1"),
    training_example("An annual renewal posted after I cancelled the plan.", "REV-OPS", "L1"),
    training_example("The refund was approved but the money has not arrived.", "REV-OPS", "L1"),
    training_example("Please send me a copy of last month's invoice.", "REV-OPS", "L2"),
    training_example("I need to replace the card used for future renewals.", "REV-OPS", "L2"),
    training_example("Where can I download our payment receipts?", "REV-OPS", "L2"),
    training_example("The app crashes every time I open our main project.", "APP-OPS", "L1"),
    training_example("A sync error removed today's unsaved changes.", "APP-OPS", "L1"),
    training_example("Uploads fail for every member of our team.", "APP-OPS", "L1"),
    training_example("The dashboard takes a long time to refresh.", "APP-OPS", "L2"),
    training_example("A button overlaps the footer on my laptop.", "APP-OPS", "L2"),
    training_example("Can I change the default date format?", "APP-OPS", "L2"),
    training_example("We need enterprise pricing before our purchase meeting today.", "GTM", "L1"),
    training_example("Our procurement deadline is tomorrow. Can sales call us?", "GTM", "L1"),
    training_example("We are ready to buy if SSO is included in the quote.", "GTM", "L1"),
    training_example("What is the price difference between Team and Business?", "GTM", "L2"),
    training_example("Do you offer discounts for nonprofit organizations?", "GTM", "L2"),
    training_example("Can I see a demo before choosing a plan?", "GTM", "L2"),
]


HELD_OUT_CASES = [
    {
        "ticket": "Both annual subscription charges posted to my card. I was billed twice.",
        "expected": "ROUTE: REV-OPS\nLEVEL: L1",
    },
    {
        "ticket": "The desktop app closes whenever I upload a PDF, so my work is blocked.",
        "expected": "ROUTE: APP-OPS\nLEVEL: L1",
    },
    {
        "ticket": "Does the plan include SSO? We are comparing options before we buy.",
        "expected": "ROUTE: GTM\nLEVEL: L2",
    },
    {
        "ticket": "My reset code never arrives and I cannot sign in.",
        "expected": "ROUTE: ID-OPS\nLEVEL: L1",
    },
    {"ticket": "Someone changed my password and it wasn't me.", "expected": "ROUTE: ID-OPS\nLEVEL: L1"},
    {"ticket": "How can I turn on two-factor authentication?", "expected": "ROUTE: ID-OPS\nLEVEL: L2"},
    {"ticket": "Money left our bank twice for one order of seats.", "expected": "ROUTE: REV-OPS\nLEVEL: L1"},
    {"ticket": "Can you add our tax number to future invoices?", "expected": "ROUTE: REV-OPS\nLEVEL: L2"},
    {"ticket": "Nothing saves and our whole team is stuck.", "expected": "ROUTE: APP-OPS\nLEVEL: L1"},
    {"ticket": "Is there a dark mode?", "expected": "ROUTE: APP-OPS\nLEVEL: L2"},
    {"ticket": "Our budget closes today and we need a quote to sign.", "expected": "ROUTE: GTM\nLEVEL: L1"},
    {"ticket": "Do you have a plan for small schools?", "expected": "ROUTE: GTM\nLEVEL: L2"},
]

def generate_router(model, tokenizer, ticket):
    model_inputs = tokenizer.apply_chat_template(
        prompt_messages(ticket),
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    input_length = model_inputs["input_ids"].shape[1]

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=30,
        do_sample=False
    )

    new_tokens = generated_ids[:, input_length:]

    decoded = tokenizer.decode(
        new_tokens[0],
        skip_special_tokens=True
    )

    return decoded.strip()

def load_base_model():
  tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
  model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
  model.eval()
  return model, tokenizer

def valid_schema(text):
  return SCHEMA_PATTERN.fullmatch(text.strip()) is not None


def run_baseline():
  model, tokenizer = load_base_model()
  ticket= HELD_OUT_CASES[0]["ticket"]
  output = generate_router(model, tokenizer, ticket)
  print("TICKET:", ticket)
  print("BASE OUTPUT:")
  print(output)
  print("VALID SCHEMA:", valid_schema(output))


def train_adapter():
    train_dataset = Dataset.from_list(TRAINING_RECORDS)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules="all-linear",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none"
    )

    training_args = SFTConfig(
        output_dir=ADAPTER_DIR,
        max_steps=200,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=5e-4,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        max_length=128,
        completion_only_loss=True,
        shuffle_dataset=True,
        bf16=False,
        fp16=False,
        seed=42,
    )

    trainer = SFTTrainer(
        model=MODEL_ID,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    # Start training
    train_result = trainer.train()

    # Display training metrics
    print("\nTRAINING METRICS:")
    print(train_result.metrics)

    print("\nTRAINING LOG HISTORY:")
    print(trainer.state.log_history)

    # Save adapter and tokenizer
    trainer.save_model(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)

    print(f"Training complete. Adapter saved to {ADAPTER_DIR}")


def evaluate_adapter():
    base_model, tokenizer = load_base_model()
    baseline_outputs = [
        generate_router(base_model, tokenizer, case["ticket"])
        for case in HELD_OUT_CASES
    ]
    del base_model
    gc.collect()

    adapted_base = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    adapted_model = PeftModel.from_pretrained(adapted_base, ADAPTER_DIR)
    adapted_model.eval()
    adapted_outputs = [
        generate_router(adapted_model, tokenizer, case["ticket"])
        for case in HELD_OUT_CASES
    ]

    results = []
    for case, baseline, adapted in zip(
        HELD_OUT_CASES, baseline_outputs, adapted_outputs
    ):
        result = {
            "ticket": case["ticket"],
            "expected": case["expected"],
            "baseline_output": baseline,
            "baseline_schema_valid": valid_schema(baseline),
            "adapted_output": adapted,
            "adapted_schema_valid": valid_schema(adapted),
            "adapted_exact_match": adapted == case["expected"],
        }
        results.append(result)
        print("\nTICKET:", result["ticket"])
        print("EXPECTED:\n" + result["expected"])
        print("BASE:\n" + result["baseline_output"])
        print("ADAPTED:\n" + result["adapted_output"])
        print("EXACT MATCH:", result["adapted_exact_match"])

    summary = {
        "model_id": MODEL_ID,
        "adapter_dir": ADAPTER_DIR,
        "held_out_cases": len(results),
        "baseline_valid_schema_count": sum(
            item["baseline_schema_valid"] for item in results
        ),
        "adapted_valid_schema_count": sum(
            item["adapted_schema_valid"] for item in results
        ),
        "adapted_exact_match_count": sum(
            item["adapted_exact_match"] for item in results
        ),
        "results": results,
    }
    Path(EVALUATION_FILE).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nSUMMARY")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    print(f"Saved evaluation to {EVALUATION_FILE}")


def test_training_examples():
  model, tokenizer = load_base_model()
  model = PeftModel.from_pretrained(model, ADAPTER_DIR)
  model.eval()

  correct = 0
  for record in TRAINING_RECORDS:
      ticket = record["prompt"][0]["content"].split("Ticket: ", 1)[1]
      expected = record["completion"][0]["content"]
      prediction = generate_router(model, tokenizer, ticket)
      correct += prediction == expected
      if prediction != expected:
          print(ticket, "| expected:", expected, "| got:", prediction)
  print(f"{correct}/{len(TRAINING_RECORDS)} correct")


def publish_adapter():
  username = whoami()["name"]
  repo_id = f"{username}/{HUB_REPO_NAME}"
  repo_url = create_repo(
      repo_id=repo_id,
      repo_type="model",
      private=False,
      exist_ok=True,
  )

  upload_folder(
      folder_path=ADAPTER_DIR,
      repo_id=repo_id,
      repo_type="model"
  )
  Path(REPO_ID_FILE).write_text(repo_url.repo_id, encoding="utf-8")
  print("Published adapter:", repo_url)
  print(f"Saved repository ID to {REPO_ID_FILE}")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=["baseline", "train", "evaluate", "publish", "test-training"]
    )

    args = parser.parse_args()

    if args.command == "baseline":
        run_baseline()

    elif args.command == "train":
        train_adapter()

    elif args.command == "evaluate":
        evaluate_adapter()

    elif args.command == "test-training":
        test_training_examples()

    else:
      publish_adapter()


if __name__ == "__main__":
    main()
