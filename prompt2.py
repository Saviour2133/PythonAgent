import os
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

def build_messages(text: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *FEW_SHOT,
        {
            "role": "user",
            "content": f'请从下面文本中抽取信息，并输出 JSON：\n"""{text}"""',
        },
    ]

def extract_profile(text: str, max_retries: int = 2) -> Profile:
    messages = build_messages(text)

    for attempt in range(max_retries + 1):
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content or ""

        try:
            return Profile.model_validate_json(raw)
        except ValidationError as e:
            if attempt == max_retries:
                raise

            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (f"上面的输出不符合要求，错误是：{e}。" 
                            "请只返回修正后的 JSON 对象，不要附加解释。"
                ),
            })

    raise RuntimeError("提取失败")

if __name__ == "__main__":
    print("输入要抽取的文本，输入 exit 或 quit 退出。")

    while True:
        text = input("\n待抽取文本：").strip()

        if text.lower() in {"exit", "quit", "退出"}:
            print("再见。")
            break

        if not text:
            continue

        try:
            profile = extract_profile(text)
            print(profile.model_dump_json(indent=2))
        except Exception as e:
            print(f"提取失败：{e}")