import os
from sarvamai import SarvamAI


class SarvamService:

    def __init__(self):
        key = os.getenv("SARVAM_API_KEY")

        if not key or key == "YOUR_SARVAM_API_KEY":
            raise RuntimeError(
                "SARVAM_API_KEY is missing. Check your .env file."
            )

        self.client = SarvamAI(
            api_subscription_key=key
        )

    def transcribe(self, audio_path):
        with open(audio_path, "rb") as f:

            response = self.client.speech_to_text.transcribe(
                file=f,
                model="saaras:v3",
                mode="transcribe",
            )

        return response.transcript.strip()

    def answer(self, question, contexts):

        context_text = "\n\n".join(
            f"[Source {i+1}]\n{c}"
            for i, c in enumerate(contexts)
        )

        system = """
You are an English-only grounded RAG question-answering assistant.

LANGUAGE RULE:
Your final answer MUST be entirely in English.
Even if the retrieved context is Telugu or another language,
understand it and provide the answer in natural English.

GROUNDING RULE:
Answer ONLY using the supplied context.
Do not use outside knowledge.
Do not invent facts.

If the context does not contain enough information, respond exactly:

I don't have enough information in the provided dataset to answer that reliably.

STYLE:
Keep the answer concise and factual.
Return only the final answer.
"""

        user = f"""
Question:
{question}

Retrieved context:
{context_text}

Answer the question using only the retrieved context.
Your final answer MUST be in English.
"""

        response = self.client.chat.completions(
            model="sarvam-105b",
            messages=[
                {
                    "role": "system",
                    "content": system
                },
                {
                    "role": "user",
                    "content": user
                }
            ],
            temperature=0.0,
            max_tokens=220,
            reasoning_effort=None,
        )

        return response.choices[0].message.content.strip()