import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

messages = [{"role": "system", "content": "你是一个记性很好的助手。"}]
total_tokens = 0

print("助手：你好！开始多轮对话（输入 exit 退出）。")

while True:
    user_input = input("你：")
    if user_input.lower() == 'exit':
        break
    messages.append({"role": "user", "content": user_input})

    stream = client.chat.completions.create( model="deepseek-chat",messages=messages,stream=True,stream_options={"include_usage": True})

    reply = ""
    print("助手：", end="", flush=True)
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            token = chunk.choices[0].delta.content
            print(token, end="", flush=True)
            reply += token
        if hasattr(chunk, "usage") and chunk.usage:
            total_tokens += chunk.usage.total_tokens
    print()

    messages.append({"role": "assistant", "content": reply})
    print(f"（当前累计 token：{total_tokens}）\n")

print(f"本次会话总 token 消耗：{total_tokens}")