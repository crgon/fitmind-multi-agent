# base_llm.py
from openai import OpenAI

class BaseLLM:
    def __init__(self, model: str, temperature: float = 0.0):
        self.model       = model
        self.temperature = temperature
        self.client      = None

    def invoke(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model       = self.model,
            messages    = [{"role": "user", "content": prompt}],
            temperature = self.temperature,
        )
        return response.choices[0].message.content  # 从response里取出文本
