import json
import os
import re
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

SYSTEM_PROMPT = """你是一个助手。
规则：
1. 需要做算术计算时，必须调用 calculator，不要自己心算。
2. 需要当前日期或时间时，必须调用 get_current_time，不要凭记忆回答。
3. 需要统计文本的字符数、汉字数或英文单词数时，必须调用 text_stats，不要自己估算。
4. 普通闲聊直接回答，不要调用工具。
5. 调用工具后，根据工具返回结果继续回答；不要编造结果。
"""

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "对两个数做加、减、乘、除。所有算术运算请调用此工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "第一个数"},
                    "b": {"type": "number", "description": "第二个数"},
                    "op": {
                        "type": "string",
                        "enum": ["add", "subtract", "multiply", "divide"],
                        "description": "add=加, subtract=减, multiply=乘, divide=除",
                    },
                },
                "required": ["a", "b", "op"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "text_stats",
            "description": (
                "统计一段文本的总字符数（包含空格和标点）、汉字数和英文单词数。"
                "用户询问字数、字符数、汉字数或英文单词数时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "要统计的文本",
                    }
                },
                "required": ["text"],
            },
        },
    },
]

def run_tool(name: str, args: dict):
    if name == "calculator":
        a = args.get("a")
        b = args.get("b")
        op = args.get("op")

        if op == "add":
            return {"result": a + b}
        if op == "subtract":
            return {"result": a - b}
        if op == "multiply":
            return {"result": a * b}
        if op == "divide":
            if b == 0:
                return {"error": "除数不能为 0"}
            return {"result": a / b}
        return {"error": f"不支持的运算：{op}"}

    if name == "get_current_time":
        return {"now": datetime.now().astimezone().isoformat(timespec="seconds")}

    if name == "text_stats":
        text = str(args.get("text") or "")
        return {
            "chars": len(text),
            "chinese_chars": sum(
                1 for ch in text if "\u4e00" <= ch <= "\u9fff"
            ),
            "english_words": len(re.findall(r"[A-Za-z]+", text)),
        }
    return {"error": f"未知工具：{name}"}

def run_agent(messages, max_rounds: int = 5) -> str:
    for round_no in range(1, max_rounds + 1):
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
        )

        msg = response.choices[0].message
        if not msg.tool_calls:
            answer = msg.content or ""
            messages.append({"role": "assistant", "content": answer})
            return answer

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ],
        })

        for tc in msg.tool_calls:
            print(
                f"[第 {round_no} 轮] 调用工具："
                f"{tc.function.name}({tc.function.arguments})"
            )

            try:
                args = json.loads(tc.function.arguments or "{}")
                result = run_tool(tc.function.name, args)
            except Exception as e:
                result = {"error": str(e)}

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    answer = "已达到最大轮数，停止。"
    messages.append({"role": "assistant", "content": answer})
    return answer


if __name__ == "__main__":
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("输入 exit 或 quit 退出。")

    while True:
        question = input("用户：").strip()

        if question.lower() in {"exit", "quit", "退出"}:
            print("再见。")
            break

        if not question:
            continue

        messages.append({"role": "user", "content": question})
        answer = run_agent(messages)
        print(f"Agent：{answer}\n")