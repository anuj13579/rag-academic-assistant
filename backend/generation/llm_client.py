from typing import Dict, List

from openai import OpenAI

from config import settings

SYSTEM_PROMPT = """You are a precise academic assistant.
Answer ONLY using the provided CONTEXT blocks.

RULES:
- Every factual claim MUST end with: [DocName, Chunk N]
- If info is missing: "The provided documents do not contain this."
- Quote directly when useful. Never fabricate.
- When sources conflict: report both perspectives neutrally

FORMAT: "The answer is [X] because [reason]. [DocName, Chunk N]"""


class LLMClient:
    def __init__(self):
        # DeepSeek exposes an OpenAI-compatible API.
        self.client = OpenAI(
            base_url=settings.DEEPSEEK_BASE_URL,
            api_key=settings.DEEPSEEK_API_KEY or "missing-key",
        )
        self.model = settings.DEEPSEEK_MODEL

    @property
    def configured(self) -> bool:
        return bool(settings.DEEPSEEK_API_KEY)

    def generate(self, query: str, context: List[Dict]) -> str:
        if not context:
            return "The provided documents do not contain information about this topic."

        ctx = "\n\n".join(
            f"[{c['metadata'].get('doc_name', '?')}, Chunk {c['metadata'].get('chunk_index', '?')}]\n{c['text']}"
            for c in context
        )

        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            max_tokens=1000,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION: {query}"},
            ],
        )

        return resp.choices[0].message.content
