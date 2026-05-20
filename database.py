"""SQLite：面试历史、问题回答"""
import sqlite3
import json
from config import DB_PATH


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS interviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            resume_text TEXT,
            job_direction TEXT,
            difficulty TEXT,
            questions_json TEXT,
            current_q_index INTEGER DEFAULT 0,
            follow_up_count INTEGER DEFAULT 0,
            status TEXT DEFAULT 'in_progress',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS interview_qa (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            interview_id INTEGER,
            question_number INTEGER,
            question TEXT,
            answer TEXT,
            follow_up_round INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (interview_id) REFERENCES interviews(id)
        );
        CREATE TABLE IF NOT EXISTS interview_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            interview_id INTEGER UNIQUE,
            total_score INTEGER,
            tech_score INTEGER,
            comm_score INTEGER,
            logic_score INTEGER,
            adapt_score INTEGER,
            project_score INTEGER,
            evaluation_json TEXT,
            suggestions TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (interview_id) REFERENCES interviews(id)
        );
    """)
    conn.commit()
    conn.close()


def create_interview(resume_text: str, job_direction: str, difficulty: str) -> int:
    conn = get_db()
    cur = conn.execute(
        "INSERT INTO interviews (resume_text, job_direction, difficulty) VALUES (?, ?, ?)",
        (resume_text, job_direction, difficulty),
    )
    conn.commit()
    interview_id = cur.lastrowid
    conn.close()
    return interview_id


def save_interview_state(interview_id: int, questions: list, q_index: int,
                          follow_up: int):
    conn = get_db()
    conn.execute(
        """UPDATE interviews SET questions_json=?, current_q_index=?, follow_up_count=?
           WHERE id=?""",
        (json.dumps(questions, ensure_ascii=False), q_index, follow_up, interview_id),
    )
    conn.commit()
    conn.close()


def get_interview_state(interview_id: int) -> dict:
    conn = get_db()
    row = conn.execute("SELECT * FROM interviews WHERE id=?", (interview_id,)).fetchone()
    conn.close()
    if not row:
        return None
    row = dict(row)
    questions = json.loads(row.get("questions_json", "[]")) if row.get("questions_json") else []
    return {
        "questions": questions,
        "current_q_index": row.get("current_q_index", 0),
        "follow_up_count": row.get("follow_up_count", 0),
        "job_direction": row.get("job_direction", ""),
        "difficulty": row.get("difficulty", ""),
    }


def save_qa(interview_id: int, question_number: int, question: str,
            answer: str, follow_up_round: int = 0):
    conn = get_db()
    conn.execute(
        """INSERT INTO interview_qa (interview_id, question_number, question, answer, follow_up_round)
           VALUES (?, ?, ?, ?, ?)""",
        (interview_id, question_number, question, answer, follow_up_round),
    )
    conn.commit()
    conn.close()


def complete_interview(interview_id: int):
    conn = get_db()
    conn.execute("UPDATE interviews SET status='completed' WHERE id=?", (interview_id,))
    conn.commit()
    conn.close()


def save_report(interview_id: int, total: int, tech: int, comm: int,
                logic: int, adapt: int, project: int, evaluation: dict, suggestions: str):
    conn = get_db()
    conn.execute(
        """INSERT OR REPLACE INTO interview_reports
           (interview_id, total_score, tech_score, comm_score, logic_score,
            adapt_score, project_score, evaluation_json, suggestions)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (interview_id, total, tech, comm, logic, adapt, project,
         json.dumps(evaluation, ensure_ascii=False), suggestions),
    )
    conn.commit()
    conn.close()


def get_interview_history(limit: int = 20) -> list[dict]:
    conn = get_db()
    rows = conn.execute(
        """SELECT i.*, r.total_score
           FROM interviews i LEFT JOIN interview_reports r ON i.id = r.interview_id
           ORDER BY i.created_at DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_interview_detail(interview_id: int) -> dict:
    conn = get_db()
    interview = conn.execute("SELECT * FROM interviews WHERE id=?", (interview_id,)).fetchone()
    qas = conn.execute(
        "SELECT * FROM interview_qa WHERE interview_id=? ORDER BY question_number, follow_up_round",
        (interview_id,),
    ).fetchall()
    report = conn.execute(
        "SELECT * FROM interview_reports WHERE interview_id=?", (interview_id,),
    ).fetchone()
    conn.close()
    return {
        "interview": dict(interview) if interview else None,
        "qa": [dict(q) for q in qas],
        "report": dict(report) if report else None,
    }
