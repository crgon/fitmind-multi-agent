from openai import OpenAI
# ollama_llm.py
from base_llm import BaseLLM

class OllamaLLM(BaseLLM):   # 继承谁？
    def __init__(self, model="qwen3:4b", temperature=0.0):
        super().__init__(model, temperature)   # 传给父类什么？
        self.client = OpenAI(
            base_url = "http://localhost:11434/v1",    # Ollama的地址
            api_key  = "ollama",    # Ollama不需要真实key
        )

# 验证
if __name__ == "__main__":
    llm  = OllamaLLM(model="qwen3:4b")
    resp = llm.invoke("只返回数字42")
    print(f"响应：{resp}")
    assert "42" in resp, "响应里应该包含42"
    print("✅ OllamaLLM 验证通过")