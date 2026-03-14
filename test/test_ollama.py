from openai import OpenAI
client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='ollama'
)
resp = client.chat.completions.create(
    model='qwen3:4b',
    messages=[{'role':'user','content':'只返回这条SQL不要其他内容：SELECT COUNT(*) FROM users'}],
    temperature=0
)
print(resp.choices[0].message.content)