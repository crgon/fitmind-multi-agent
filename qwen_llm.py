
# qwen_llm.py
from openai import OpenAI
from base_llm import BaseLLM
import os
from dotenv import load_dotenv

load_dotenv()
class QwenLLM(BaseLLM):
    def __init__(self, model="qwen-turbo", temperature=0.0):
        super().__init__(model, temperature)

        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("请设置环境变量 DASHSCOPE_API_KEY")

        self.client = OpenAI(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",  # 填千问的接口地址
            api_key=api_key,  # 填读取到的key变量
        )

    def invoke(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
        )
        result = response.choices[0].message.content

        return result


if __name__ == "__main__":
    # 加载并打印调试信息
    result = load_dotenv(verbose=True)  # verbose=True 会打印加载结果
    print(f"load_dotenv 结果: {result}")
    llm = QwenLLM(model="qwen-turbo")
    resp = llm.invoke("只返回数字42，不要其他内容")
    print(f"响应：{resp}")
    assert "42" in resp
    print("✅ QwenLLM 验证通过")
