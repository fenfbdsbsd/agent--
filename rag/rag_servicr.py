import sys
from pathlib import Path

# 允许直接运行本文件：python rag/rag_servicr.py
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from collections import defaultdict

from typing import List, Tuple

# 原有模块
from rag.vector_store import VectorStoreService
from utils.config_handler import chroma_conf
from model.factory import chat_model, embedding_model
from utils.logger_handler import logger

# 重排序模型（已禁用，避免网络问题）
# from BCEmbedding import RerankerModel


class RAGService:
    def __init__(self, vector_store_service: VectorStoreService | None = None):
        """初始化RAG服务，创建所有必要组件"""
        # 1. 向量库与向量检索器（与上传共用同一实例）
        self.vs = vector_store_service or VectorStoreService()
        self.vector_retriever = self.vs.vector_store.as_retriever(
            search_kwargs={"k": chroma_conf['k']}  # 增加分数阈值，过滤低相关文档
        )

        # 2. 初始化BM25检索器（带异常处理）
        self.bm25_retriever = self._init_bm25()

        # 3. 查询重写Prompt（优化模板，提升生成质量）
        self.rewrite_prompt = PromptTemplate(
            template="""你是专业的查询优化专家，擅长生成多样化且精准的检索查询。
根据用户原始问题，生成3个语义相近但表达方式不同的改写查询，用于知识库检索。
要求：
1. 每个查询独立一行，不要编号、不要多余内容
2. 覆盖不同角度，包含关键词和语义表达
3. 保持与原问题相同的核心意图

问题：{query}
3个改写查询：
""".strip(),
            input_variables=["query"]
        )

        # 4. 问答Prompt（优化指令，增强答案可靠性）
        self.answer_prompt = PromptTemplate(
            template="""请严格根据以下提供的上下文回答用户问题，遵循以下规则：
1. 只使用上下文信息，绝对不编造内容
2. 答案要简洁明了，重点突出
3. 若上下文没有相关信息，直接回复"未找到相关信息"
4. 引用上下文关键内容，保持准确性

上下文：
{context}

问题：{query}
回答：
""".strip(),
            input_variables=["context", "query"]
        )

    def _init_bm25(self) -> BM25Retriever:
        """初始化BM25检索器，从向量库获取所有文档"""
        try:
            docs_data = self.vs.vector_store.get(include=["documents", "metadatas"])
            documents = [Document(page_content=doc, metadata=meta) 
                        for doc, meta in zip(docs_data["documents"], docs_data["metadatas"])]
            
            if not documents:
                logger.warning("向量库中无文档，BM25检索器初始化失败")
                return BM25Retriever.from_texts(["无文档可用"], k=chroma_conf['k'])
            
            logger.info(f"BM25检索器初始化成功，加载{len(documents)}个文档")
            return BM25Retriever.from_documents(documents, k=chroma_conf['k'])
        
        except Exception as e:
            logger.error(f"BM25检索器初始化失败: {str(e)}")
            raise RuntimeError("BM25检索器初始化失败") from e

    def refresh_retrievers(self):
        """上传新文档后刷新向量检索器和 BM25 检索器。"""
        self.vector_retriever = self.vs.vector_store.as_retriever(
            search_kwargs={"k": chroma_conf["k"]}
        )
        self.bm25_retriever = self._init_bm25()

    def rewrite_query(self, query: str) -> List[str]:
        """
        查询重写：生成3个优化后的查询
        Args:
            query: 用户原始查询
        Returns:
            3个改写后的查询列表
        """
        try:
            chain = self.rewrite_prompt | chat_model | StrOutputParser()
            res = chain.invoke({"query": query})
            queries = [q.strip() for q in res.split("\n") if q.strip()]
            
            # 确保生成3个查询，不足则补全
            while len(queries) < 3:
                queries.append(query)  # 补原始查询，保证数量
            
            return queries[:3]  # 严格返回3个
        
        except Exception as e:
            logger.error(f"查询重写失败: {str(e)}")
            return [query] * 3  # 失败时返回3个原始查询

    def rrf_fusion(self, retrieved_lists: List[List[Document]], k: int = 60) -> List[Document]:
        """
        标准RRF(倒数排名融合)算法：融合多个检索结果
        Args:
            retrieved_lists: 多个检索器返回的文档列表 [[doc1,doc2], [doc3,doc4]]
            k: 平滑常数，默认60(业界标准)
        Returns:
            融合排序后的文档列表
        """
        scores = defaultdict(float)
        doc_map = {}

        for docs in retrieved_lists:
            for rank, doc in enumerate(docs, start=1):
                # 使用page_content+metadata组合作为唯一键，避免重复
                key = f"{doc.page_content[:50]}|{str(doc.metadata.get('source', ''))}"
                doc_map[key] = doc
                scores[key] += 1.0 / (k + rank)

        # 按分数降序排序
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[k] for k, _ in sorted_items]

    def hybrid_retrieve(self, queries: List[str]) -> List[Document]:
        """
        混合检索：并行执行BM25和向量检索，然后RRF融合
        Args:
            queries: 多个查询字符串
        Returns:
            融合后的Top10文档
        """
        all_bm25 = []
        all_vec = []

        for q in queries:
            try:
                # 并行执行检索（可优化为异步）
                bm25_docs = self.bm25_retriever.invoke(q)
                vec_docs = self.vector_retriever.invoke(q)
                
                all_bm25.append(bm25_docs)
                all_vec.append(vec_docs)
                
                logger.info(f"查询'{q}' - BM25返回{len(bm25_docs)}个文档，向量返回{len(vec_docs)}个文档")
            
            except Exception as e:
                logger.error(f"检索查询'{q}'失败: {str(e)}")
                continue

        # RRF融合所有检索结果
        if not (all_bm25 + all_vec):
            logger.warning("所有检索器均未返回结果")
            return []

        fused_docs = self.rrf_fusion(all_bm25 + all_vec)
        return fused_docs[:10]  # 取Top10

    def rerank(self, query: str, docs: List[Document]) -> List[Document]:
        """
        重排序（已禁用，直接返回文档）
        Args:
            query: 用户原始查询
            docs: 待排序的文档列表
        Returns:
            重排序后的Top5文档
        """
        if not docs:
            return []
        
        # 禁用重排序，直接返回前5个文档
        return docs[:5]

    def build_context(self, docs: List[Document]) -> str:
        """构建上下文字符串，包含文档内容和元数据"""
        context_parts = []
        for i, doc in enumerate(docs, 1):
            # 包含文档来源信息，提升答案可信度
            source = doc.metadata.get('source', f"文档{i}")
            context_part = f"【{source}】\n{doc.page_content}"
            context_parts.append(context_part)
        
        return "\n\n---\n\n".join(context_parts)

    def query(self, user_query: str) -> Tuple[str, List[Document]]:
        """
        完整RAG流程入口
        Args:
            user_query: 用户查询
        Returns:
            生成的答案和使用的文档列表
        """
        logger.info(f"开始处理查询: {user_query}")

        # 1. 查询重写
        queries = self.rewrite_query(user_query)
        logger.info(f"生成的改写查询: {queries}")

        # 2. 混合检索 + RRF融合
        docs = self.hybrid_retrieve(queries)
        logger.info(f"RRF融合后文档数量: {len(docs)}")

        # 3. 重排序
        docs = self.rerank(user_query, docs)
        logger.info(f"重排序后文档数量: {len(docs)}")

        # 4. 生成答案
        if not docs:
            answer = "未找到相关信息"
        else:
            context = self.build_context(docs)
            answer = (self.answer_prompt | chat_model | StrOutputParser()).invoke({
                "query": user_query,
                "context": context
            })

        logger.info("查询处理完成")
        return answer, docs


if __name__ == '__main__':
    rag = RAGService()
    answer, docs = rag.query("扫地机器人怎么保养")
    print("最终答案：", answer)
    print("引用文档数：", len(docs))
    