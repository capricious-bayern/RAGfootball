from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL
from src.graph_db import graph_db
from src.local_llm import LocalLLM

class RAGEngine:
    def __init__(self, local_llm: LocalLLM):
        # RAGEngine 负责“检索 + 组装上下文 + 生成”：
        # - 检索：用 SentenceTransformer 把 query 转成向量，调用 Neo4j 向量索引召回节点
        # - 上下文：对召回的节点做少量图遍历，拼成可读的 context_text
        # - 生成：把 (question + context_text) 交给本地 LocalLLM
        self.embed_model = SentenceTransformer(EMBEDDING_MODEL)
        self.local_llm = local_llm

    def get_embedding(self, text):
        # 把文本编码成向量（维度与 EMBEDDING_MODEL 对应）
        return self.embed_model.encode(text).tolist()

    def vector_search(self, index_name, query_embedding, top_k=3):
        """
        Generic vector search wrapper.
        """
        # Neo4j 向量查询入口：db.index.vector.queryNodes
        # 需要提前在 ETL 阶段创建对应 index（player_index/match_index/fact_index）
        query = f"""
        CALL db.index.vector.queryNodes($index_name, $k, $embedding)
        YIELD node, score
        RETURN node, score
        """
        try:
            results = graph_db.query(query, {
                "index_name": index_name,
                "k": top_k,
                "embedding": query_embedding
            })
            return results
        except Exception as e:
            # Index might not exist yet
            print(f"Vector search failed for {index_name}: {e}")
            return []

    def query_system(self, user_question):
        # 1) 向量召回：分别从 Player/Match/FactChunk 三类索引找相关节点
        query_embedding = self.get_embedding(user_question)
        
        # Search Players
        player_results = self.vector_search("player_index", query_embedding, top_k=3)
        
        # Search Matches
        match_results = self.vector_search("match_index", query_embedding, top_k=3)
        
        # Search Facts
        fact_results = self.vector_search("fact_index", query_embedding, top_k=3)
        
        context_parts = []
        
        # 2) 图遍历 + 上下文拼接：把“召回节点 + 相关关系”整理成人类可读证据
        
        # Process Players
        if player_results:
            context_parts.append("--- Relevant Players found via Vector Search ---")
            for record in player_results:
                node = record['node']
                player_name = node.get('name')
                club = node.get('current_club', 'Unknown')
                context_parts.append(f"Player: {player_name} (Club: {club}, Goals 24/25: {node.get('goals_2425', 0)})")
                
                # Graph Traversal: Find recent matches scored in or played in?
                # Prompt says: "If a Player node is found -> Find their recent Match nodes via :SCORED_IN or :PLAYED_IN"
                # Since we only modeled :SCORED_IN for players in ETL (from goalscorers.csv), we use that.
                
                traversal_query = """
                MATCH (p:Player {name: $name})-[:SCORED_IN]->(m:Match)
                RETURN m.date as date, m.home_team as home, m.away_team as away, m.tournament as tournament, m.home_score as hs, m.away_score as as_
                ORDER BY m.date DESC LIMIT 3
                """
                matches = graph_db.query(traversal_query, {"name": player_name})
                if matches:
                    context_parts.append(f"  Recent Matches where {player_name} scored:")
                    for m in matches:
                        context_parts.append(f"    - {m['date']}: {m['home']} vs {m['away']} ({m['hs']}-{m['as_']}) [{m['tournament']}]")

        # Process Matches
        if match_results:
            context_parts.append("\n--- Relevant Matches found via Vector Search ---")
            for record in match_results:
                node = record['node']
                match_info = f"Match: {node.get('home_team')} vs {node.get('away_team')} on {node.get('date')} ({node.get('home_score')}-{node.get('away_score')})"
                context_parts.append(match_info)
                
                # Graph Traversal: Find teams? Already have teams in match info.
                # Maybe find scorers?
                scorers_query = """
                MATCH (p:Player)-[:SCORED_IN]->(m:Match {date: $date, home_team: $home_team, away_team: $away_team})
                RETURN p.name as scorer
                """
                scorers = graph_db.query(scorers_query, {
                    "date": node.get('date'), "home_team": node.get('home_team'), "away_team": node.get('away_team')
                })
                if scorers:
                    names = [s['scorer'] for s in scorers]
                    context_parts.append(f"  Scorers in this match: {', '.join(names)}")

        # Process Facts
        if fact_results:
            context_parts.append("\n--- Relevant General Knowledge (Facts) ---")
            for record in fact_results:
                node = record['node']
                context_parts.append(f"Fact: {node.get('text')}")

        context_text = "\n".join(context_parts)
        
        # 3) 生成：把问题 + 上下文交给本地大模型生成最终回答
        answer = self.local_llm.generate(user_question, context_text)
        return answer
