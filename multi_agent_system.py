import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MODEL = "gpt-4o-mini"

def call_llm(prompt, system="You are a helpful AI"):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )
    return response.choices[0].message.content


def planner(task):
    prompt = f"""
你是规划Agent。
请将以下任务拆解为清晰的步骤（编号）：

任务：
{task}
"""
    return call_llm(prompt)


def executor(step):
    prompt = f"""
你是执行Agent。
请完成以下步骤，并给出详细结果：

步骤：
{step}
"""
    return call_llm(prompt)


def critic(result):
    prompt = f"""
你是评估Agent。
请对以下结果进行评价（0-100分），并给出改进建议：

结果：
{result}

输出格式：
评分：xx
建议：xxx
"""
    return call_llm(prompt)


def run_multi_agent(task):
    print(f"\n🚀 原始任务：{task}\n")

    plan = planner(task)
    print("📌 规划结果：\n", plan)

    steps = [s for s in plan.split("\n") if s.strip()]

    for step in steps:
        print(f"\n⚙️ 执行步骤：{step}")
        result = executor(step)
        print("📄 执行结果：\n", result)

        review = critic(result)
        print("🧠 评估结果：\n", review)


if __name__ == "__main__":
    task = "写一篇关于人工智能在医疗中的应用分析报告"
    run_multi_agent(task)
