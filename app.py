"""Flask主应用：路由 + 面试编排（DB存储状态）"""
import os
import uuid
from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename

from config import MAX_QUESTIONS
from database import (
    init_db, create_interview, save_qa, complete_interview, save_report,
    get_interview_detail, get_interview_history,
    save_interview_state, get_interview_state,
)
from pdf_parser import parse_resume_pdf
from agents import ask_question_node, decide_next_node
from langgraph_workflow import run_preparation, run_evaluation

app = Flask(__name__)
app.secret_key = "ai-interviewer-secret-2026"

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def _load_answers(interview_id: int) -> list[dict]:
    """从DB加载已有的回答"""
    detail = get_interview_detail(interview_id)
    answers = []
    for qa in detail.get("qa", []):
        answers.append({
            "question": qa["question"],
            "answer": qa["answer"],
            "q_index": qa["question_number"] - 1,
            "follow_up": qa["follow_up_round"],
        })
    return answers


@app.route("/")
def index():
    history = get_interview_history(limit=10)
    return render_template("index.html", history=history)


@app.route("/start", methods=["POST"])
def start_interview():
    """上传简历 → LangGraph准备阶段 → 进入面试"""
    file = request.files.get("resume")
    job_direction = request.form.get("job_direction", "")
    difficulty = request.form.get("difficulty", "实习面试")

    resume_text = ""
    if file and file.filename:
        filepath = os.path.join(UPLOAD_DIR, secure_filename(file.filename))
        file.save(filepath)
        if file.filename.endswith(".pdf"):
            resume_text = parse_resume_pdf(filepath)
        elif file.filename.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8") as f:
                resume_text = f.read()

    # LangGraph阶段A
    prep_result = run_preparation(resume_text, job_direction, difficulty)
    questions = prep_result.get("questions", [])

    # 存入数据库
    interview_id = create_interview(resume_text, job_direction, difficulty)
    save_interview_state(interview_id, questions, 0, 0)

    return redirect(url_for("interview_page", interview_id=interview_id))


@app.route("/interview/<int:interview_id>")
def interview_page(interview_id):
    """面试对话页——从DB读状态"""
    state = get_interview_state(interview_id)
    if not state:
        return redirect(url_for("report_page", interview_id=interview_id))

    questions = state["questions"]
    q_idx = state["current_q_index"]
    follow_up = state["follow_up_count"]

    if q_idx >= len(questions):
        return redirect(url_for("report_page", interview_id=interview_id))

    # 加载已有回答
    answers = _load_answers(interview_id)

    # 生成当前问题（首次进入或回答后刷新都走这里）
    current_q = ask_question_node({
        "questions": questions,
        "current_q_index": q_idx,
        "follow_up_count": follow_up,
        "answers": answers,
    })
    current_question = current_q.get("current_question", "")

    detail = get_interview_detail(interview_id)

    return render_template(
        "interview.html",
        interview_id=interview_id,
        question=current_question,
        q_index=q_idx,
        total_q=len(questions),
        follow_up=follow_up,
        history=detail["qa"],
        job=state["job_direction"],
        difficulty=state["difficulty"],
    )


@app.route("/interview/<int:interview_id>/answer", methods=["POST"])
def submit_answer(interview_id):
    """用户提交回答 → LLM决策 → 更新DB → 返回"""
    state = get_interview_state(interview_id)
    if not state:
        return redirect(url_for("index"))

    answer_text = request.form.get("answer", "").strip()
    if not answer_text:
        return redirect(url_for("interview_page", interview_id=interview_id))

    questions = state["questions"]
    q_idx = state["current_q_index"]
    follow_up = state["follow_up_count"]
    answers = _load_answers(interview_id)

    # 保存实际问的问题（追问时问题文本和原题不同）
    actual_question = request.form.get("actual_question", "")
    if not actual_question:
        actual_question = questions[q_idx]["question"] if q_idx < len(questions) else ""

    answers.append({
        "question": actual_question,
        "answer": answer_text,
        "q_index": q_idx,
        "follow_up": follow_up,
    })

    # 存QA记录——用实际问的问题
    save_qa(interview_id, q_idx + 1, actual_question, answer_text, follow_up)

    # LLM决策
    decision = decide_next_node({
        "questions": questions,
        "current_q_index": q_idx,
        "follow_up_count": follow_up,
        "answers": answers,
    })

    action = decision.get("next_action", "next_question")
    new_q_idx = decision.get("current_q_index", q_idx + 1)
    new_follow_up = decision.get("follow_up_count", 0)

    # 更新DB状态
    save_interview_state(interview_id, questions, new_q_idx, new_follow_up)

    # 判断是否结束
    if action == "end_interview" or new_q_idx >= len(questions):
        complete_interview(interview_id)

        # LangGraph阶段B：并行评估
        # 只评估实际回答过的题目（去重，用实际问的问题文本）
        seen_indices = set()
        actual_qa = []
        for a in answers:
            qi = a.get("q_index", 0)
            if qi not in seen_indices:
                seen_indices.add(qi)
                actual_qa.append({
                    "question": a["question"],  # 用实际问的问题，不是原始题目
                    "answer": a["answer"],
                    "q_index": qi,
                    "follow_up": a.get("follow_up", 0),
                })
        actual_questions = [{"question": qa["question"]} for qa in actual_qa]
        eval_result = run_evaluation(actual_questions, actual_qa)

        report = {
            "total_score": eval_result.get("total_score", 0),
            "tech_score": eval_result.get("tech_score", 0),
            "comm_score": eval_result.get("comm_score", 0),
            "logic_score": eval_result.get("logic_score", 0),
            "adapt_score": eval_result.get("adapt_score", 0),
            "project_score": eval_result.get("project_score", 0),
            "evaluation": {
                "tech": eval_result.get("tech_evaluations", []),
                "comm": eval_result.get("comm_evaluations", []),
            },
            "suggestions": eval_result.get("suggestions", ""),
        }

        save_report(
            interview_id,
            report["total_score"],
            report["tech_score"],
            report["comm_score"],
            report["logic_score"],
            report["adapt_score"],
            report["project_score"],
            report["evaluation"],
            report["suggestions"],
        )
        return redirect(url_for("report_page", interview_id=interview_id))

    return redirect(url_for("interview_page", interview_id=interview_id))


@app.route("/report/<int:interview_id>")
def report_page(interview_id):
    import json
    detail = get_interview_detail(interview_id)
    if not detail["report"]:
        return "报告尚未生成", 404

    report = detail["report"].copy()
    # evaluation_json是JSON字符串，解析为dict供模板使用
    if isinstance(report.get("evaluation_json"), str):
        try:
            report["evaluation"] = json.loads(report["evaluation_json"])
        except json.JSONDecodeError:
            report["evaluation"] = {"tech": [], "comm": []}

    return render_template(
        "report.html",
        interview=detail["interview"],
        report=report,
        qa=detail["qa"],
    )


@app.route("/history")
def history_page():
    history = get_interview_history(limit=50)
    return render_template("history.html", history=history)


if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)
