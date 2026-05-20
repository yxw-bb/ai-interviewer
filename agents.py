"""LangGraph Agent节点——每个节点是一个独立职能的Agent"""
import json
from config import client, CHAT_MODEL, MAX_QUESTIONS, MAX_FOLLOW_UPS


# =============================================
# Node 1: 简历解析Agent
# =============================================
def parse_resume_node(state: dict) -> dict:
    """从简历文本中提取结构化信息：技能、项目、经验、教育"""
    resume = state.get("resume_text", "")
    if not resume:
        return {"resume_info": {}, "questions": []}

    prompt = f"""分析以下简历，提取结构化信息，输出JSON：

简历内容：
{resume[:3000]}

输出格式：
{{
    "name": "姓名",
    "skills": ["技能1", "技能2", ...],
    "projects": [{{"name": "项目名", "tech": "技术栈", "detail": "你在其中的工作"}}, ...],
    "experience": [{{"company": "公司/单位", "role": "角色", "duration": "时间"}}, ...],
    "education": {{"school": "学校", "major": "专业", "degree": "学历"}}
}}

只输出JSON，不要其他文字。"""

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    content = resp.choices[0].message.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        info = json.loads(content)
    except json.JSONDecodeError:
        info = {"skills": [], "projects": [], "experience": [], "education": {}}

    return {"resume_info": info}


# =============================================
# Node 2: 岗位匹配Agent——生成面试题纲
# =============================================
def match_job_node(state: dict) -> dict:
    """根据简历+岗位方向+难度，生成面试题纲"""
    info = state.get("resume_info", {})
    direction = state.get("job_direction", "")
    difficulty = state.get("difficulty", "实习面试")

    prompt = f"""你是一位资深技术面试官。请根据候选人简历和岗位方向设计面试题纲。

岗位方向：{direction}
面试难度：{difficulty}
候选人技能：{info.get('skills', [])}
候选人项目：{info.get('projects', [])}

请生成{MAX_QUESTIONS}道面试题，涵盖：
1. 基础知识（2题）
2. 项目深挖（2题）
3. 场景设计/综合能力（2题）

输出JSON格式：
{{"questions": [
    {{"id": 1, "category": "基础/项目/场景", "question": "面试题内容", "scoring_points": ["评分点1", "评分点2"]}},
    ...
]}}

只输出JSON。"""

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    content = resp.choices[0].message.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        data = json.loads(content)
        questions = data.get("questions", [])
    except json.JSONDecodeError:
        questions = [{"id": 1, "category": "基础", "question": "请简单介绍一下你自己和你的技术背景。"}]

    return {
        "questions": questions,
        "current_q_index": 0,
        "follow_up_count": 0,
        "answers": [],
        "next_action": "ask",
    }


# =============================================
# Node 3: 提问Agent
# =============================================
def ask_question_node(state: dict) -> dict:
    """提出当前问题（可能是首次提问，也可能是追问的变形版）"""
    questions = state.get("questions", [])
    idx = state.get("current_q_index", 0)
    follow_up = state.get("follow_up_count", 0)
    answers = state.get("answers", [])

    if idx >= len(questions):
        return {"next_action": "end_interview", "current_question": ""}

    base_q = questions[idx]["question"]

    if follow_up == 0:
        # 首次提问
        question_text = f"【第{idx + 1}题】{base_q}"
    else:
        # 追问：让LLM基于上一轮回答生成一个更深的问题
        last_answer = answers[-1].get("answer", "") if answers else ""
        prompt = f"""你是一位面试官。候选人回答了一个问题，请基于他的回答追问一个更深层次的问题。

原问题：{base_q}
候选人回答：{last_answer[:500]}

追问方向：考察更深的理解、具体细节、或者候选人没提到的重要方面。
追问要求：自然、不重复原问题、让候选人感受到压力但不至于无法回答。

只输出这一句追问，不要带前缀。"""

        resp = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=200,
        )
        question_text = resp.choices[0].message.content.strip()

    return {"current_question": question_text, "next_action": "wait_answer"}


# =============================================
# Node 4: 判断Agent（LLM决策路由）
# =============================================
def decide_next_node(state: dict) -> dict:
    """LLM判断下一步：追问 / 下一题 / 结束面试"""
    questions = state.get("questions", [])
    idx = state.get("current_q_index", 0)
    follow_up = state.get("follow_up_count", 0)
    answers = state.get("answers", [])
    last_answer = answers[-1].get("answer", "") if answers else ""

    if idx >= len(questions):
        return {"next_action": "end_interview"}

    # 如果追问次数达到上限，直接下一题
    if follow_up >= MAX_FOLLOW_UPS:
        return {
            "next_action": "next_question",
            "current_q_index": idx + 1,
            "follow_up_count": 0,
        }

    prompt = f"""你是一位面试官。判断候选人对当前问题的回答是否足够深入，决定下一步。

当前题目（第{idx + 1}题/{len(questions)}题）：{questions[idx]['question'][:200]}
已追问次数：{follow_up}/{MAX_FOLLOW_UPS}
候选人最新回答：{last_answer[:500]}

判断标准：
- 回答太浅/太泛/缺细节 → "follow_up"（追问深挖）
- 回答比较完整，基本覆盖考点 → "next_question"（换下一题）
- 已回答完5题以上 → "end_interview"（可以收尾）

只输出一个词：follow_up / next_question / end_interview"""

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=10,
    )
    decision = resp.choices[0].message.content.strip().lower()

    if "follow" in decision and follow_up < MAX_FOLLOW_UPS:
        return {"next_action": "follow_up", "follow_up_count": follow_up + 1}
    elif "end" in decision and idx >= 2:
        return {"next_action": "end_interview"}
    else:
        return {
            "next_action": "next_question",
            "current_q_index": idx + 1,
            "follow_up_count": 0,
        }


# =============================================
# Node 5/6/7: 并行评估Agent
# =============================================
def _eval_dimension(question: str, answer: str, dimension: str) -> dict:
    """通用评估函数：让LLM给某个维度打分"""
    prompt = f"""你是一位面试评估专家。请对候选人的回答进行评估。

面试题：{question}
候选人回答：{answer[:800]}
评估维度：{dimension}

请输出JSON：
{{"score": 0-100的整数分, "good_points": ["亮点1", "亮点2"], "weak_points": ["不足1", "不足2"], "tip": "一条具体改进建议(15字以内)"}}

只输出JSON。"""

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=300,
    )
    content = resp.choices[0].message.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"score": 70, "good_points": [], "weak_points": [], "tip": "继续加油"}


def eval_all_answers(state: dict) -> dict:
    """对所有QA做并行评估准备——返回Send列表"""
    questions = state.get("questions", [])
    answers = state.get("answers", [])
    return {
        "qa_pairs": [
            {"question": q["question"], "answer": a.get("answer", ""),
             "category": q.get("category", "")}
            for q, a in zip(questions, answers)
        ]
    }


def tech_eval_node(state: dict) -> dict:
    """技术能力评估"""
    qa_pairs = state.get("qa_pairs", [])
    evaluations = []
    tech_scores = []
    for qa in qa_pairs:
        if qa["answer"]:
            ev = _eval_dimension(qa["question"], qa["answer"], "技术深度与准确性")
            evaluations.append({**qa, **ev})
            tech_scores.append(ev.get("score", 70))

    avg_tech = int(sum(tech_scores) / len(tech_scores)) if tech_scores else 70
    return {"tech_score": avg_tech, "tech_evaluations": evaluations}


def comm_eval_node(state: dict) -> dict:
    """沟通表达评估"""
    qa_pairs = state.get("qa_pairs", [])
    evaluations = []
    comm_scores = []
    for qa in qa_pairs:
        if qa["answer"]:
            ev = _eval_dimension(qa["question"], qa["answer"], "表达清晰度与逻辑性")
            evaluations.append({**qa, **ev})
            comm_scores.append(ev.get("score", 70))

    avg_comm = int(sum(comm_scores) / len(comm_scores)) if comm_scores else 70
    return {"comm_score": avg_comm, "comm_evaluations": evaluations}


def improve_eval_node(state: dict) -> dict:
    """改进建议生成——汇总所有评估，输出可执行的改进方案"""
    qa_pairs = state.get("qa_pairs", [])
    if not qa_pairs:
        return {"suggestions": "无足够数据生成建议。"}

    summary = "\n".join([
        f"Q: {qa['question'][:100]}\nA: {qa['answer'][:200]}"
        for qa in qa_pairs if qa["answer"]
    ])

    prompt = f"""你是一位职业发展顾问。根据候选人的面试表现，给出3-5条具体的改进建议。

面试内容：
{summary[:2000]}

要求：
1. 每条建议具体可执行，不要泛泛而谈
2. 按重要性排序
3. 每条建议不超过50字

输出格式（每条一行）：
1. [建议内容]
2. [建议内容]
..."""

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=400,
    )
    suggestions = resp.choices[0].message.content.strip()
    return {"suggestions": suggestions}


# =============================================
# Node 8: 报告生成Agent
# =============================================
def generate_report_node(state: dict) -> dict:
    """汇总所有评估结果，计算总分，生成最终报告"""
    tech = state.get("tech_score", 70)
    comm = state.get("comm_score", 70)
    logic = state.get("logic_score", 70)
    adapt = state.get("adapt_score", 70)
    project = state.get("project_score", 70)

    total = int(tech * 0.35 + comm * 0.20 + logic * 0.20 + adapt * 0.10 + project * 0.15)

    # 如果没有单独的逻辑/适应/项目分，用技术和表达分估算
    if not state.get("logic_score"):
        logic = int(tech * 0.8 + comm * 0.2)
    if not state.get("adapt_score"):
        adapt = int(comm * 0.7 + 30)
    if not state.get("project_score"):
        project = int(tech * 0.6 + comm * 0.4)

    total = int(tech * 0.35 + comm * 0.20 + logic * 0.20 + adapt * 0.10 + project * 0.15)

    return {
        "total_score": total,
        "tech_score": tech,
        "comm_score": comm,
        "logic_score": logic,
        "adapt_score": adapt,
        "project_score": project,
        "report_complete": True,
    }
