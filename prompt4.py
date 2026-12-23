import os
import re
from collections import Counter
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
SYSTEM_PROMPT = "你是一个回答简洁的中文助手。"
QUESTION = "请用一句话解释什么是 AI Agent，不超过 30 个字。"
TEMPERATURES = [0, 1.0]
RUNS = 10
def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def ask_once(temperature: float) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": QUESTION},
    ]
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        temperature=temperature,
    )
    content = response.choices[0].message.content or ""
    return normalize(content)

def main():
    print(f"问题：{QUESTION}")
    print(f"每个温度运行 {RUNS} 次，只改变 temperature。\n")
    summary = []
    for temperature in TEMPERATURES:
        answers = [ask_once(temperature) for _ in range(RUNS)]
        counter = Counter(answers)

        same_count = counter.most_common(1)[0][1] if counter else 0
        unique_count = len(counter)

        print(f"temperature={temperature}")
        print(f"完全相同的回答：{same_count}/{RUNS}")
        print(f"不同回答的种类：{unique_count}")
        print("回答分布：")

        for answer, count in counter.most_common():
            print(f"  {count} 次：{answer}")

        summary.append((temperature, same_count, unique_count))
        print()

    print("汇总比较")
    print("temperature | 完全相同 | 不同回答种类")

    for temperature, same_count, unique_count in summary:
        print(
            f"{str(temperature):>11} | {same_count:>8}/{RUNS} | "
            f"{unique_count:>12}"
        )

if __name__ == "__main__":
    main()