import os
from dotenv import load_dotenv
load_dotenv()

import gradio as gr

from rag_engine import RAGEngine

engine = None
startup_error = None

try:
    engine = RAGEngine()
except Exception as e:
    startup_error = str(e)

def run(audio, typed_question):
    global engine

    if startup_error and engine is None:
        return "", f"Startup error: {startup_error}", "", ""

    if typed_question and typed_question.strip():
        result = engine.answer_text(typed_question.strip())
    else:
        result = engine.run_audio(audio)

    transcript = result.get("transcript", "")
    answer = result.get("answer", "")
    timings = result.get("timings", {})

    sources = result.get("sources", [])
    source_text = "\n".join(
        f"- {s['source_id']} | {s['strategy']} | score={s['score']} | {s['preview']}"
        for s in sources
    ) or "No sources returned."

    metrics = "\n".join(
        f"{k}: {v} ms" for k, v in timings.items()
    )

    return transcript, answer, source_text, metrics

with gr.Blocks(title="Voice RAG • MSMARCO-XI") as demo:
    gr.Markdown(
        """
# 🎙️ Voice RAG
### MSMARCO-XI • AI4Bharat

Speak a question. The system transcribes it, retrieves evidence using
multiple chunking strategies, generates a grounded answer, and runs guardrails.
"""
    )

    with gr.Row():
        audio = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="🎤 Voice question",
        )
        typed = gr.Textbox(
            label="Optional text question",
            placeholder="Or type a question here...",
            lines=3,
        )

    button = gr.Button("🚀 Ask", variant="primary")

    transcript = gr.Textbox(label="🗣️ Transcription")
    answer = gr.Textbox(label="🤖 Grounded answer", lines=5)
    sources = gr.Textbox(label="📚 Retrieved sources", lines=8)
    metrics = gr.Textbox(label="⚡ Latency analytics", lines=6)

    button.click(
        fn=run,
        inputs=[audio, typed],
        outputs=[transcript, answer, sources, metrics],
    )

    gr.Markdown(
        """
### Guardrails
- Rejects unsafe patterns
- Rejects low-confidence retrieval
- Forces the LLM to use retrieved context only
- Runs a post-generation grounding similarity check

> Note: latency shown by the app is measured on your machine/network and
> should not be presented as a guaranteed <200 ms result unless your benchmark
> actually demonstrates it.
"""
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True,
    )
