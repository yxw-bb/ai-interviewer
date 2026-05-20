"""配置模块"""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)

CHAT_MODEL = "deepseek-chat"
DB_PATH = os.path.join(os.path.dirname(__file__), "interview.db")

# 面试配置
MAX_QUESTIONS = 6       # 最多出几道题
MAX_FOLLOW_UPS = 3      # 每道题最多追问几次
PASS_SCORE = 80         # 多少分算"通过"
