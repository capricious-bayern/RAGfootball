from neo4j import GraphDatabase
from src.config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

class GraphDB:
    # GraphDB 是对 Neo4j Driver 的轻量封装：
    # - 统一管理连接
    # - 提供 query/clear_db/create_vector_index 等核心能力
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def update_driver(self, uri, user, password):
        # 运行中动态切换连接配置（例如从 sidebar 重新配置）
        if self.driver:
            self.driver.close()
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        # 关闭 driver
        self.driver.close()

    def query(self, cypher_query, params=None):
        # 执行一段 Cypher 并返回记录列表（neo4j Record）
        if params is None:
            params = {}
        with self.driver.session() as session:
            result = session.run(cypher_query, params)
            return [record for record in result]

    def clear_db(self):
        # 清空整个图（用于重建知识图谱）
        query = "MATCH (n) DETACH DELETE n"
        self.query(query)
        print("Database cleared.")

    def create_vector_index(self, index_name, node_label, property_name, vector_dimensions=384, similarity_function="cosine"):
        """
        创建 Neo4j 向量索引（用于 db.index.vector.queryNodes）：
        - index_name：索引名，例如 player_index
        - node_label：节点标签，例如 Player
        - property_name：向量属性名，例如 embedding
        - vector_dimensions：向量维度，需要与 embedding 模型一致（all-MiniLM-L6-v2 -> 384）
        """
        # Try to create index if it doesn't exist
        query = f"""
        CREATE VECTOR INDEX {index_name} IF NOT EXISTS
        FOR (n:{node_label})
        ON (n.{property_name})
        OPTIONS {{indexConfig: {{
         `vector.dimensions`: {vector_dimensions},
         `vector.similarity_function`: '{similarity_function}'
        }}}}
        """
        try:
            self.query(query)
            print(f"Vector index '{index_name}' created on :{node_label}({property_name}).")
        except Exception as e:
            print(f"Error creating vector index {index_name}: {e}")

# Singleton instance
graph_db = GraphDB()
