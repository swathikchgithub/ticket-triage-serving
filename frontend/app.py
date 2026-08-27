"""Gradio frontend for HF Spaces (free CPU tier - this does no inference
itself, it just calls the RunPod backend's /predict endpoint over HTTP).

Deliberately decoupled from any specific backend instance: the backend URL
is a runtime input, not hardcoded, so this frontend works identically
whether the backend pod is running continuously or spun up fresh right
before a demo - it just needs the current URL pasted in.
"""

import gradio as gr
import requests

EXAMPLE_TICKETS = [
    ["VPN connection keeps dropping every few minutes",
     "Hi IT, I'm James Ortega from Sales. VPN connection keeps dropping every few minutes. "
     "This started roughly this morning. I've already tried reconnecting the VPN client "
     "but the issue persists."],
    ["Entire east wing has no network access",
     "Hi IT, the whole east wing floor lost internet about an hour ago, nobody on "
     "Engineering can work."],
    ["Password reset email never arrived",
     "Hello, this is Wei Chen (HR). Password reset email never arrived, related to Workday. "
     "I need this resolved so I can process payroll."],
]


def classify_ticket(backend_url, subject, description):
    if not backend_url.strip():
        return "⚠️ Enter the backend URL first (from the RunPod Connect tab, e.g. https://xxxx-8000.proxy.runpod.net)", "", "", ""
    if not subject.strip() or not description.strip():
        return "⚠️ Enter both a subject and description", "", "", ""

    try:
        resp = requests.post(
            f"{backend_url.rstrip('/')}/predict",
            json={"subject": subject, "description": description},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return (
            "✅",
            data["category"],
            data["priority"],
            f"{data['severity_justification']}\n\n(inference: {data['latency_ms']:.0f}ms)",
        )
    except requests.exceptions.ConnectionError:
        return "❌ Couldn't reach the backend — is the RunPod pod running and the URL correct?", "", "", ""
    except requests.exceptions.Timeout:
        return "❌ Backend timed out after 30s", "", "", ""
    except Exception as e:
        return f"❌ {e}", "", "", ""


with gr.Blocks(title="IT Ticket Triage") as demo:
    gr.Markdown(
        "# IT Ticket Triage\n"
        "Fine-tuned Qwen2.5-1.5B (QLoRA) classifying IT support tickets by category and priority. "
        "This frontend runs free on HF Spaces; inference happens on a separate GPU backend "
        "([code](https://github.com/swathikchgithub/ticket-triage-serving), "
        "[write-up](https://github.com/swathikchgithub/llm-lora-ticket-triage))."
    )

    backend_url = gr.Textbox(
        label="Backend URL",
        placeholder="https://xxxx-8000.proxy.runpod.net",
        info="Spun up on demand — see the repo's docs/DEPLOY.md for how to get this URL",
    )

    with gr.Row():
        with gr.Column():
            subject = gr.Textbox(label="Ticket subject")
            description = gr.Textbox(label="Ticket description", lines=4)
            submit = gr.Button("Classify", variant="primary")
            gr.Examples(examples=EXAMPLE_TICKETS, inputs=[subject, description])
        with gr.Column():
            status = gr.Textbox(label="Status", interactive=False)
            category = gr.Textbox(label="Category", interactive=False)
            priority = gr.Textbox(label="Priority", interactive=False)
            justification = gr.Textbox(label="Severity justification", interactive=False, lines=3)

    submit.click(
        classify_ticket,
        inputs=[backend_url, subject, description],
        outputs=[status, category, priority, justification],
    )

if __name__ == "__main__":
    demo.launch()
