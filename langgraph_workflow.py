"""
LangGraph工作流：面试官Agent编排

Graph结构：
    parse_resume → match_job → [面试循环: 提问→判断→追问/下一题] → 并行评估 → 报告生成

面试循环由Flask端控制（因为每步需要用户输入），
LangGraph负责两大自动阶段：
  阶段A: 简历解析 → 题纲生成（parse_resume + match_job）
  阶段B: 并行评估 → 报告生成（3个Agent并行打分 + 汇总）
"""
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, END
from langgraph.constants import Send
from agents import (
    parse_resume_node, match_job_node,
    eval_all_answers, tech_eval_node, comm_eval_node,
    improve_eval_node, generate_report_node,
)


# =============================================
# State定义
# =============================================
class InterviewState(TypedDict):
    # 输入
    resume_text: str
    job_direction: str
    difficulty: str

    # 简历解析结果
    resume_info: dict

    # 题纲
    questions: list[dict]
    current_q_index: int
    follow_up_count: int

    # 问答记录
    answers: list[dict]
    current_question: str
    next_action: str  # ask / wait_answer / follow_up / next_question / end_interview

    # 评估结果（并行填充）
    qa_pairs: list[dict]
    tech_score: int
    comm_score: int
    logic_score: int
    adapt_score: int
    project_score: int
    tech_evaluations: list  # 技术逐题点评
    comm_evaluations: list  # 表达逐题点评
    suggestions: str

    # 最终报告
    total_score: int
    report_complete: bool


# =============================================
# 阶段A: 准备阶段Graph（自动）
# =============================================
prep_graph = StateGraph(InterviewState)
prep_graph.add_node("parse_resume", parse_resume_node)
prep_graph.add_node("match_job", match_job_node)
prep_graph.set_entry_point("parse_resume")
prep_graph.add_edge("parse_resume", "match_job")
prep_graph.add_edge("match_job", END)
prep = prep_graph.compile()


# =============================================
# 阶段B: 评估阶段Graph（并行Agent）
# =============================================
eval_graph = StateGraph(InterviewState)
eval_graph.add_node("eval_all", eval_all_answers)
eval_graph.add_node("tech_eval", tech_eval_node)
eval_graph.add_node("comm_eval", comm_eval_node)
eval_graph.add_node("improve_eval", improve_eval_node)
eval_graph.add_node("generate_report", generate_report_node)

eval_graph.set_entry_point("eval_all")

# 并行分发：eval_all → [tech_eval, comm_eval, improve_eval] 同时跑
def fanout_to_evaluators(state: InterviewState):
    """Send: 把一个state同时分发给3个评估Agent"""
    return [
        Send("tech_eval", state),
        Send("comm_eval", state),
        Send("improve_eval", state),
    ]

eval_graph.add_conditional_edges("eval_all", fanout_to_evaluators, ["tech_eval", "comm_eval", "improve_eval"])

# 3个并行Agent都完成后 → 汇总报告
eval_graph.add_edge("tech_eval", "generate_report")
eval_graph.add_edge("comm_eval", "generate_report")
eval_graph.add_edge("improve_eval", "generate_report")
eval_graph.add_edge("generate_report", END)

eval_runner = eval_graph.compile()


# =============================================
# 便捷调用
# =============================================
def run_preparation(resume_text: str, job_direction: str, difficulty: str) -> dict:
    """执行准备阶段：解析简历 + 生成题纲"""
    result = prep.invoke({
        "resume_text": resume_text,
        "job_direction": job_direction,
        "difficulty": difficulty,
        "questions": [],
        "answers": [],
        "current_q_index": 0,
        "follow_up_count": 0,
        "next_action": "ask",
    })
    return result


def run_evaluation(questions: list[dict], answers: list[dict]) -> dict:
    """执行评估阶段：并行评估 + 生成报告"""
    result = eval_runner.invoke({
        "questions": questions,
        "answers": answers,
        "qa_pairs": [],
        "tech_score": 0,
        "comm_score": 0,
        "logic_score": 0,
        "adapt_score": 0,
        "project_score": 0,
        "tech_evaluations": [],
        "comm_evaluations": [],
        "suggestions": "",
        "total_score": 0,
        "report_complete": False,
    })
    return result
