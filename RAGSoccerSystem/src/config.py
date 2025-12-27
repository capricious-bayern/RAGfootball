import os
from dotenv import load_dotenv

load_dotenv()

# Neo4j 连接配置：
# - 推荐放在环境变量里（.env / 系统环境变量），避免把密码写进代码仓库
# - 默认值用于本地 Neo4j Desktop 场景
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

# 向量检索所用的 embedding 模型
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# 本地 CSV 数据目录
DATA_PATH = "data/"

# 本地大模型（Qwen2.5-7B）配置：
# - MODEL_ID：HuggingFace/ModelScope 的模型标识
# - MODEL_DIR：下载缓存目录
# - DEVICE：优先使用 GPU（cuda）
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_DIR = "models/"
DEVICE = "cuda"
