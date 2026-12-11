import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv(override=True)
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)
messages = [{"role": "system", "content": "你是一个记性很好的小助手。"}]
print("助手：你好！开始多轮对话（输入 exit 退出）。")
while True:
    user_input = input("用户：")
    if user_input.lower() == 'exit':
        break
    messages.append({"role": "user", "content": user_input})
    response = client.chat.completions.create(model="deepseek-chat",messages=messages,stream=False)
    reply = response.choices[0].message.content
    print(f"助手：{reply}")
    messages.append({"role": "assistant", "content": reply})