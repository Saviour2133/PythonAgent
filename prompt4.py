import json
import os
from collections import Counter
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv(override=True)
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

class Profile(BaseModel):
    name: str
    age: Optional[int] = Field(default=None, ge=0, le=150)
    city: Optional[str] = None
    skills: list[str] = []

SYSTEM_PROMPT = """你是信息抽取器。
从用户提供的文本中抽取 name、age、city、skills 四个字段。
字段定义：
- name：姓名，字符串。
- age：年龄，整数；文本没有提到就填 null。
- city：城市，字符串；文本没有提到就填 null。
- skills：文本中明确提到的技能、专业能力或工具，字符串数组。
  例如“做设计的”可以填 ["设计"]；没有就填 []。
规则：
1. 只输出一个 JSON 对象，不要输出任何解释，不要使用 markdown 代码块。
2. 不要编造文本中没有的信息。
3. 输出必须是合法的 json 对象。
"""

FEW_SHOT = [
    {
        "role": "user",
        "content": '请从下面文本中抽取信息，并输出 JSON：\n"""王芳在上海做设计工作，今年 28 岁，会 Photoshop 和 Figma。"""',
    },
    {
        "role": "assistant",
        "content": '{"name":"王芳","age":28,"city":"上海","skills":["设计","Photoshop","Figma"]}',
    },
    {
        "role": "user",
        "content": '请从下面文本中抽取信息，并输出 JSON：\n"""李明住在北京，会 Python 和 SQL。"""',
    },
    {
        "role": "assistant",
        "content": '{"name":"李明","age":null,"city":"北京","skills":["Python","SQL"]}',
    },
]

TEXT = "我今天联系了小红，她住在上海，是做设计的。"
TEMPERATURES = [0, 1.0]
RUNS = 10

def build_messages(text: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT,
        {
            "role": "user",
            "content": f'请从下面文本中抽取信息，并输出 JSON：\n"""{text}"""',
        },
    ]


def ask_once(text: str, temperature: float):
    messages = build_messages(text)
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        response_format={"type": "json_object"},
        temperature=temperature,
    )
    raw = response.choices[0].message.content or ""
    try:
        json.loads(raw)
        json_ok = True
    except json.JSONDecodeError:
        json_ok = False

    profile = None
    try:
        profile = Profile.model_validate_json(raw)
    except ValidationError:
        profile = None

    canonical = None
    if profile is not None:
        canonical = json.dumps(
            profile.model_dump(),
            ensure_ascii=False,
            sort_keys=True,
        )

    return {
        "raw": raw,
        "json_ok": json_ok,
        "profile": profile,
        "canonical": canonical,
    }

def main():
    print(f"每个温度运行 {RUNS} 次，输入、Prompt、模型都相同，只改变 temperature。")
    summary = []
    for temperature in TEMPERATURES:
        results = [ask_once(TEXT, temperature) for _ in range(RUNS)]

        json_ok_count = sum(1 for r in results if r["json_ok"])
        pydantic_ok_count = sum(1 for r in results if r["profile"] is not None)

        canonical_outputs = [
            r["canonical"] for r in results if r["canonical"] is not None
        ]
        counter = Counter(canonical_outputs)

        same_count = counter.most_common(1)[0][1] if counter else 0
        unique_count = len(counter)

        print(f"temperature={temperature}")
        print(f"JSON 可解析：{json_ok_count}/{RUNS}")
        print(f"Pydantic 通过：{pydantic_ok_count}/{RUNS}")
        print(f"完全相同的结果：{same_count}/{RUNS}")
        print(f"不同结果的种类：{unique_count}")

        print("结果分布：")
        for output, count in counter.most_common():
            print(f"  {count} 次：{output}")

        if not counter:
            print("  全部校验失败，没有可比较的结果")

        summary.append(
            (
                temperature,
                json_ok_count,
                pydantic_ok_count,
                same_count,
                unique_count,
            )
        )
        print()

    print("汇总比较")
    print("temperature | JSON可解析 | Pydantic通过 | 完全相同 | 不同结果种类")

    for temperature, json_ok_count, pydantic_ok_count, same_count, unique_count in summary:
        print(
            f"{str(temperature):>11} | {json_ok_count:>10}/{RUNS} | "
            f"{pydantic_ok_count:>12}/{RUNS} | {same_count:>8}/{RUNS} | "
            f"{unique_count:>12}"
        )


if __name__ == "__main__":
    main()