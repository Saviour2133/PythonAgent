import json
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
SYSTEM_PROMPT = """你是信息抽取器。
从用户提供的文本中抽取 name、age、city、skills 四个字段。
字段要求：
- name：字符串
- age：整数；找不到填 null
- city：字符串；找不到填 null
- skills：字符串数组；找不到填 []
要求：
1. 只输出一个 JSON 对象，不要输出任何解释。
2. 不要使用 markdown 代码块。
3. 不要编造文本中没有的信息。
"""

RUNS = 3
def run_baseline(text: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"请从下面文本中抽取信息，并输出 JSON：\n\"\"\"{text}\"\"\"",
        },
    ]

    for i in range(1, RUNS + 1):
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            # 不写 response_format，不开启 JSON 模式
        )

        content = response.choices[0].message.content or ""
        print(f"\n===== 第 {i} 次输出 =====")
        print(content)

        try:
            json.loads(content)
            print("这次输出可直接解析为 JSON")
        except json.JSONDecodeError as e:
            print(f"不能直接解析为 JSON：{e}")


if __name__ == "__main__":
    print("输入要抽取的文本，输入 exit 或 quit 退出。每次输入会调用模型 3 次。")

    while True:
        text = input("\n待抽取文本：").strip()

        if text.lower() in {"exit", "quit", "退出"}:
            print("再见。")
            break

        if not text:
            continue

        run_baseline(text)