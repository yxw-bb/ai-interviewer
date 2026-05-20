"""Flask主应用：路由 + 面试编排"""
import os
import uuid
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from werkzeug.utils import secure_filename

from config import MAX_QUESTIONS
from database import init_db, create_interview, save_qa, complete_interview, save_report, get_interview_detail, get_interview_history
from pdf_parser import parse_resume_pdf
from agents import ask_question_node, decide_next_node
from langgraph_workflow import run_preparation, run_evaluation

app = Flask(__name__)
app.secret_key = "ai-interviewer-secret-2026"

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.route("/")
def index():
    """首页"""
    history = get_interview_history(limit=10)
    return render_template("index.html", history=history)


@app.route("/start", methods=["POST"])
def start_interview():
    """上传简历 → 解析 → 生成题纲 → 进入面试"""
    file = request.files.get("resume")
    job_direction = request.form.get("job_direction", "")
    difficulty = request.form.get("difficulty", "实习面试")

    resume_text = ""
    if file and file.filename.endswith(".pdf"):
        filepath = os.path.join(UPLOAD_DIR, secure_filename(file.filename))
        file.save(filepath)
        resume_text = parse_resume_pdf(filepath)

    # LangGraph阶段A：解析简历 + 生成题纲
    prep_result = run_preparation(resume_text, job_direction, difficulty)

    # 存入数据库
    interview_id = create_interview(resume_text, job_direction, difficulty)

    # 把题纲存到session
    session[f"interview_{interview_id}"] = {
        "questions": prep_result.get("questions", []),
        "current_q_index": 0,
        "follow_up_count": 0,
        "answers": [],
        "job_direction": job_direction,
        "difficulty": difficulty,
    }

    return redirect(url_for("interview_page", interview_id=interview_id))


@app.route("/interview/<int:interview_id>")
def interview_page(interview_id):
    """面试对话页"""
    key = f"interview_{interview_id}"
    state = session.get(key)
    if not state:
        detail = get_interview_detail(interview_id)
        if detail["interview"] and detail["interview"]["status"] == "in_progress":
            return "面试状态异常，请重新开始", 400
        return redirect(url_for("report_page", interview_id=interview_id))

    # 当前是否是刚进入（需要出第一题）
    if not request.args.get("answered"):
        q = ask_question_node({
            "questions": state["questions"],
            "current_q_index": state["current_q_index"],
            "follow_up_count": state["follow_up_count"],
            "answers": state["answers"],
        })
        state["current_question"] = q.get("current_question", "")
        session[key] = state

    detail = get_interview_detail(interview_id)

    return render_template(
        "interview.html",
        interview_id=interview_id,
        question=state.get("current_question", ""),
        q_index=state["current_q_index"],
        total_q=len(state["questions"]),
        follow_up=state["follow_up_count"],
        history=detail["qa"],
        job=state["job_direction"],
        difficulty=state["difficulty"],
    )


@app.route("/interview/<int:interview_id>/answer", methods=["POST"])
def submit_answer(interview_id):
    """用户提交回答 → LLM判断 → 追问/下一题/结束"""
    key = f"interview_{interview_id}"
    state = session.get(key)
    if not state:
        return redirect(url_for("index"))

    answer_text = request.form.get("answer", "").strip()
    if not answer_text:
        return redirect(url_for("interview_page", interview_id=interview_id))

    # 保存回答
    q_idx = state["current_q_index"]
    questions = state["questions"]
    question_text = questions[q_idx]["question"] if q_idx < len(questions) else ""

    state["answers"].append({
        "question": question_text,
        "answer": answer_text,
        "q_index": q_idx,
        "follow_up": state["follow_up_count"],
    })

    save_qa(interview_id, q_idx + 1, question_text, answer_text, state["follow_up_count"])

    # LLM决策
    decision = decide_next_node({
        "questions": questions,
        "current_q_index": q_idx,
        "follow_up_count": state["follow_up_count"],
        "answers": state["answers"],
    })

    action = decision.get("next_action", "next_question")
    state["current_q_index"] = decision.get("current_q_index", q_idx + 1)
    state["follow_up_count"] = decision.get("follow_up_count", 0)
    session[key] = state

    if action == "end_interview" or state["current_q_index"] >= len(questions):
        # 进入评估阶段——LangGraph并行评估
        complete_interview(interview_id)

        eval_result = run_evaluation(questions, state["answers"])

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

        session.pop(key, None)
        return redirect(url_for("report_page", interview_id=interview_id))

    return redirect(url_for("interview_page", interview_id=interview_id, answered="1"))


@app.route("/report/<int:interview_id>")
def report_page(interview_id):
    """面试报告页"""
    detail = get_interview_detail(interview_id)
    if not detail["report"]:
        return "报告尚未生成", 404

    return render_template(
        "report.html",
        interview=detail["interview"],
        report=detail["report"],
        qa=detail["qa"],
    )


@app.route("/history")
def history_page():
    """历史记录页"""
    history = get_interview_history(limit=50)
    return render_template("history.html", history=history)


if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)
