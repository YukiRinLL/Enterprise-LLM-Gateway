import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"
)

response = client.chat.completions.create(
    model="gpt-o3-mini",
    messages=[{"role": "user", "content": "你好，请自我介绍一下"}]
)

print(response.choices[0].message.content)
