# 足球知识图谱 RAG 系统（本地 Qwen 推理版）

一个模块化的知识图谱 + 检索增强生成（RAG）系统，面向足球领域的融合检索与问答。系统统一历史比赛、现代球员数据与体育问答知识到 Neo4j 图数据库中，并通过向量索引实现“向量检索 + 图谱游走”的混合检索。生成阶段采用本地部署的 Qwen2.5-7B-Instruct，在 RTX 4090 上进行加速推理，无需外部 API。

## 目录
- 项目简介
- 功能亮点
- 架构总览（三阶段流程）
- 项目结构
- 环境与依赖
- 安装与运行
- 配置说明（本地模型与数据库）
- ETL 数据流水线（详细设计）
- RAG 检索与生成逻辑（详细设计）
- UI 使用流程
- 常见问题与排错
- 性能与可扩展性建议
- 安全与合规
- 路线图

## 项目简介
- 数据统一入图：历史比赛（CSV）、现代球员（HuggingFace）、体育问答（HuggingFace）
- 节点嵌入：为 `Match`、`Player`、`FactChunk` 生成嵌入，建立 Neo4j 向量索引
- 本地推理：使用 Qwen2.5-7B-Instruct，基于 Transformers 在 GPU 上推理
- 交互应用：Streamlit 前端一键构建与聊天问答

## 功能亮点
- 一键构建知识图谱（UI 按钮触发 ETL，带进度条）
- 混合检索：向量召回 + 图谱游走，召回实体并获取关联比赛细节
- 本地 LLM：Qwen2.5-7B-Instruct 自动下载与加载，GPU 加速，无需外部 API

## 架构总览（三阶段流程）
1) 建造阶段（ETL Pipeline）
- 数据源：
  - CSV：`results.csv`、`goalscorers.csv`、`former_names.csv`
  - 现代数据：`3zden/fbref-prices-data`（可替换为 24/25 赛季性能数据集）
  - 知识数据：`leomaurodesenv/QASports2`（`config=soccer`）
- 清洗与融合：名称映射、数字清洗、文本序列化为摘要用于嵌入
- 入库：构建节点与关系，同时写入 `embedding`
2) 检索阶段（Retrieval）
- 向量召回：查询 `Player`、`Match`、`FactChunk` 三类向量索引
- 图谱游走：沿 `SCORED_IN`、`PLAYED_IN` 关联查询补全细节
3) 生成阶段（Local Generation）
- 上下文拼装后，调用本地 Qwen 模型推理，返回答案
面试话术（30 秒）：
- “我将历史、现代与知识问答数据统一入图并建立向量索引；提问时先做向量召回，再用图谱游走获取关联细节；最后在本地 Qwen2.5-7B-Instruct 上生成答案，实现可控、低成本、高性能的 RAG。”

## 项目结构
```
football-graph-rag/
├── data/                      # CSV：results.csv, goalscorers.csv, former_names.csv
├── models/                    # 本地模型缓存目录（自动下载 Qwen）
├── src/
│   ├── __init__.py
│   ├── config.py              # 配置：Neo4j、Embedding 模型、Qwen 本地路径
│   ├── graph_db.py            # Neo4j 访问层：连接、查询、向量索引
│   ├── local_llm.py           # 本地 LLM：模型下载、加载与推理
│   ├── etl_pipeline.py        # ETL：CSV/HF -> 清洗 -> 入图
│   └── rag_engine.py          # 检索与生成：向量检索 + 图谱游走 + 本地生成
├── app.py                     # Streamlit 网页应用
└── requirements.txt           # 依赖清单
```

## 环境与依赖
- Python ≥ 3.10
- Neo4j 5.x（支持向量索引）
- GPU：RTX 4090（推荐，自动 `device_map=auto` 使用 GPU）
- 依赖：
  - `torch`, `transformers`, `accelerate`, `modelscope`, `streamlit`, `neo4j`, `pandas`, `datasets`, `sentence-transformers`
安装：
```
pip install -r requirements.txt
```

## 安装与运行
1) 准备 CSV 数据
- 将 `results.csv`、`goalscorers.csv`、`former_names.csv` 放入 `data/`
2) 启动 Neo4j
- 本地或远程均可，确认 URI/用户/密码
3) 启动网页应用
```
streamlit run app.py
```
- 侧边栏填写 Neo4j 连接，点击 “Update Configuration” 更新驱动
- 点击 “Build Knowledge Graph” 运行 ETL（进度条展示）
- 主界面聊天提问；侧栏显示 “Model Status: Loaded on GPU (RTX 4090)”

## 配置说明（本地模型与数据库）
- 文件：`src/config.py`
```
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
EMBEDDING_MODEL="all-MiniLM-L6-v2"
MODEL_ID="Qwen/Qwen2.5-7B-Instruct"
MODEL_DIR="models/"
DEVICE="cuda"
```
- 无需任何外部 LLM API Key

## ETL 数据流水线（详细设计）
- 初始化：加载 `SentenceTransformer`（`all-MiniLM-L6-v2`）生成嵌入
- 历史比赛（CSV）：
  - 创建 `Match` 节点与 `Team` 关系，生成比赛摘要嵌入
  - 创建 `Player` 与 `SCORED_IN` 进球关系
- 现代球员（HuggingFace）：
  - 加载 `3zden/fbref-prices-data`（示例），清洗、合并到 `Player`
  - 更新 `current_club`、`position`、`goals_2425`、`assists_2425`，并生成嵌入
  - 建立 `(Player)-[:FROM_NATION]->(Nation)`
- 体育问答（HuggingFace）：
  - 加载 `leomaurodesenv/QASports2`，创建 `FactChunk` 并生成嵌入
- 索引创建：
  - `Player.embedding`、`Match.embedding`、`FactChunk.embedding` 三类向量索引

## RAG 检索与生成逻辑（详细设计）
- 向量检索：对问题向量化后查询三类索引各 Top-3
- 图谱游走：
  - 命中 `Player`：沿 `SCORED_IN` 查询最近比赛
  - 命中 `Match`：查询进球球员
- 生成：将上下文与问题输入本地 Qwen 的聊天模板进行生成

## UI 使用流程
- 侧边栏：Neo4j 连接；模型状态指示（Loaded on GPU）
- 按钮：
  - “Update Configuration” 更新 Neo4j 连接
  - “Build Knowledge Graph” 触发 ETL（进度条）
- 主区：聊天输入，调用本地 Qwen 推理返回答案

## 常见问题与排错
- 模型下载缓慢：`modelscope` 优先下载，失败则回退 HuggingFace；可配置镜像或离线缓存到 `models/`
- GPU 未使用：`device_map=auto` 自动分配；检查 CUDA 与 `torch` 版本
- CSV 缺失：ETL 将跳过历史数据并提示
- Neo4j 向量索引失败：确认 Neo4j 版本与权限；或外置向量库替代

## 性能与可扩展性建议
- 批量写入：用 `UNWIND` 批写节点关系
- 预建索引：如 `Player(name)` 加速 MERGE
- 更大模型：切换更高参数 Qwen，并使用半精度/量化节省显存
- 生成参数：调整 `temperature`、`top_p` 平衡稳定性与多样性

## 安全与合规
- 无外部 LLM API；仅本地推理
- 不在日志中输出数据库密码
- 数据使用遵循源站许可

## 路线图
- 引入 Reranking 与答案置信度
- 自动化评测脚本（QASports2）
- 增量更新与数据缓存
- 多模型切换（本地与云端可插拔）

## 关键命令
- 安装依赖：`pip install -r requirements.txt`
- 启动应用：`streamlit run app.py`
- 切换数据集：编辑 `src/etl_pipeline.py` 的数据集名称

## 文件定位与说明
- 配置中心：`src/config.py`
- 图数据库访问层：`src/graph_db.py`
- 本地模型：`src/local_llm.py`
- 数据流水线：`src/etl_pipeline.py`
- 检索与生成：`src/rag_engine.py`
- 前端入口：`app.py`
