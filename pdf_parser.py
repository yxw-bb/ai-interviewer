"""简历PDF解析"""
from pypdf import PdfReader


def parse_resume_pdf(file_path: str) -> str:
    """从PDF提取文本，去除空行和多余空白"""
    reader = PdfReader(file_path)
    lines = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            for line in text.split("\n"):
                line = line.strip()
                if line:
                    lines.append(line)
    return "\n".join(lines)


def extract_key_info(resume_text: str) -> dict:
    """用LLM提取简历关键信息（技能、项目、经验）"""
    # 这个在agents.py里调用LLM来做
    return {"text": resume_text}
