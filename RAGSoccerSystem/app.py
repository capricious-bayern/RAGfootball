import streamlit as st
import time
from src.local_llm import LocalLLM
from src.rag_engine import RAGEngine
from src.etl_pipeline import ETLPipeline
from src.graph_db import graph_db

# Page Config
st.set_page_config(
    page_title="Football Graph RAG",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern look
st.markdown("""
<style>
    .stChatInputContainer {
        padding-bottom: 20px;
    }
    .stButton button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
    }
</style>
""", unsafe_allow_html=True)

# 1. Resource Caching
@st.cache_resource(show_spinner="Loading Qwen2.5-7B on GPU... (This may take a minute)")
def load_llm_engine():
    """
    Load the LocalLLM and RAGEngine only once.
    Returns: (LocalLLM, RAGEngine)
    """
    try:
        # 这里是整个应用最“重”的部分：首次加载会下载/加载 7B 模型到 GPU
        # 利用 cache_resource 保证整个 Streamlit 会话周期只初始化一次
        # Initialize Local LLM
        # This will download/load the model to GPU
        llm = LocalLLM()
        
        # Initialize RAG Engine with the loaded LLM
        rag = RAGEngine(llm)
        
        return llm, rag
    except Exception as e:
        return None, None

# Load resources immediately
llm, rag_engine = load_llm_engine()

# Check if model loaded successfully
if llm is None:
    st.error("Critical Error: Failed to load Qwen2.5-7B model. Please check logs/console.")
    st.stop()

# Sidebar Configuration
with st.sidebar:
    st.title("⚽ Football Graph RAG")
    st.markdown("---")
    
    # Status Indicators
    st.subheader("System Status")
    
    # Neo4j Status
    neo4j_placeholder = st.empty()
    try:
        # 探活 Neo4j：连接不可用时给出友好提示，避免用户一进来就“黑屏”
        graph_db.driver.verify_connectivity()
        neo4j_placeholder.success("🟢 Neo4j: Connected")
    except Exception:
        neo4j_placeholder.error("🔴 Neo4j: Disconnected")
        st.error("Connection failed. Please start Neo4j Desktop.")
    
    # Model Status
    st.success("🟢 Model: Loaded (RTX 4090)")
    
    st.markdown("---")
    
    # Action Button: Build Knowledge Graph
    st.subheader("Knowledge Graph")
    st.info("Click below to ingest data from CSVs & HuggingFace into Neo4j.")
    
    if st.button("🏗️ Build/Reset Knowledge Graph"):
        try:
            # Use st.status to show progress
            with st.status("Building Knowledge Graph...", expanded=True) as status:
                st.write("Initializing ETL Pipeline...")
                # 点击后执行 ETL：清库 + 三路数据源导入 + 建索引
                pipeline = ETLPipeline()
                pipeline.run_pipeline()
                status.update(label="Knowledge Graph Built Successfully!", state="complete", expanded=False)
            
            st.toast("Knowledge Graph updated successfully!", icon="✅")
            
            # Re-verify connectivity just in case
            try:
                graph_db.driver.verify_connectivity()
                neo4j_placeholder.success("🟢 Neo4j: Connected")
            except:
                pass
                
        except Exception as e:
            st.error(f"ETL Pipeline Failed: {e}")

# Main Chat Interface
st.title("Ask me anything about Football History & Stats")
st.caption("Powered by Local Qwen2.5-7B-Instruct & Neo4j Graph Database")

# Session State for Chat History
if "messages" not in st.session_state:
    # messages: [{role: "user"|"assistant", content: str}, ...]
    st.session_state.messages = []

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ex: Who is the top scorer of Man City?"):
    # 1. Add User Message to State
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Query the RAG System
                # query_system returns the answer string
                # rag_engine 内部会：向量召回 -> 图遍历补充上下文 -> 本地大模型生成
                response = rag_engine.query_system(prompt)
                
                # Display Response
                st.markdown(response)
                
                # Add Assistant Message to State
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                error_msg = f"Error generating response: {e}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
