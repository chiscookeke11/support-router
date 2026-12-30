
from pathlib import Path

import gradio as gr
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REPO_ID = Path("repo_id.txt").read_text(encoding="utf-8").strip()
TASK_PREFIX = "Route this support ticket using the internal routing schema.\n\nTicket: "

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model = PeftModel.from_pretrained(base_model, REPO_ID)
model.eval()


def route_ticket(ticket):
    if not ticket.strip():
        return "Enter a support ticket."

    messages = [{"role": "user", "content": TASK_PREFIX + ticket.strip()}]
    model_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    input_length = model_inputs["input_ids"].shape[1]
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=20,
        do_sample=False,
    )
    decoded = tokenizer.decode(
        generated_ids[:, input_length:],
        skip_special_tokens=True,
    )
    output = decoded[0] if isinstance(decoded, list) else decoded
    return output.strip()


demo = gr.Interface(
    fn=route_ticket,
    inputs=gr.Textbox(
        lines=4,
        label="Support ticket",
        placeholder="Describe the customer's issue without sensitive data.",
    ),
    outputs=gr.Textbox(label="Internal route"),
    title="Support Ticket Router",
    description="A compact language model adapted with a LoRA support-routing policy.",
    examples=[
        ["My reset code never arrives and I cannot sign in."],
        ["I was charged twice for the same subscription."],
        ["Does the plan include SSO before we buy?"],
    ],
    flagging_mode="never",
    analytics_enabled=False,
)

demo.launch(share=True)
