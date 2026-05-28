# 导入向量数据库Chroma（新版官方包，无警告）
import sys
from pathlib import Path

# 允许直接运行本文件：python rag/vector_store.py
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_chroma import Chroma
# 导入配置读取工具（读取chroma的配置参数）
from utils.config_handler import chroma_conf
# 导入嵌入模型工厂（提供文本转向量的模型）
from model.factory import embedding_model
# 导入LangChain文本分割器（把长文本切成小块）
from langchain_text_splitters import RecursiveCharacterTextSplitter
# 系统文件/路径操作库
import os
import hashlib
import datetime  # 时间格式化
# 日志工具（打印info、error日志）
from utils.logger_handler import logger
# 路径工具（获取绝对路径，避免路径报错）
from utils.path_tool import get_abs_path
# 文件处理工具：MD5、文件列表、PDF/TXT加载器
from utils.file_handler import get_file_hex, listdir_with_allowed_type, pdf_loader, text_loader

# 向量库服务类：负责文档加载、分片、入库、检索
class VectorStoreService():
    # 初始化方法：创建向量库、初始化文本分片器
    def __init__(self):
        # 初始化Chroma向量数据库
        self.vector_store = Chroma(
            # 向量库集合名称（相当于数据库表名）
            collection_name=chroma_conf['collection_name'],
            # 文本转向量的模型（必须提前定义好）
            embedding_function=embedding_model,
            # 向量库持久化保存目录（存在本地磁盘，重启不丢失）
            persist_directory=get_abs_path(chroma_conf['persist_directory'])
        )

        # 初始化文本分片器：把长文本切成小片段，方便检索
        self.splitter = RecursiveCharacterTextSplitter(
            # 每个文本块的最大长度
            chunk_size=chroma_conf['chunk_size'],
            # 块之间的重叠长度（保证上下文不丢失）
            chunk_overlap=chroma_conf['chunk_overlap'],
            # 分片分隔符（按段落、换行、空格切分）
            separators=chroma_conf['separators'],
            # 计算长度的方法：直接用len()
            length_function=len
        )

    # 获取检索器（对外提供查询接口）
    def get_retriever(self):
        # 返回一个检索器，search_kwargs={"k": 数字} 代表召回最相似的top-k条结果
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf['k']})

    # ===================== 最终修改：文档入库时间 =====================
    def add_metadata_to_docs(self, documents, file_path, file_md5: str = ""):
        """
        为文档自动绑定元数据（文件名、路径、类型、入库时间）
        :param documents: 加载的文档列表
        :param file_path: 文件路径
        :return: 带元数据的文档
        """
        filename = os.path.basename(file_path)
        file_type = file_path.split('.')[-1].lower()
        
        # 你指定的代码：获取当前时间（文档入库时间）并格式化
        create_time = datetime.datetime.now().timestamp()
        format_time = datetime.datetime.fromtimestamp(create_time).strftime("%Y-%m-%d %H:%M:%S")
        
        for doc in documents:
            doc.metadata = {
                "source": file_path,       # 文件完整路径
                "filename": filename,      # 文件名
                "file_type": file_type,    # 文件类型（pdf/txt）
                "insert_time": format_time # 文档入库时间（标准格式）
            }
            if file_md5:
                doc.metadata["file_md5"] = file_md5
        return documents

    def _compute_file_md5(self, file_path: str) -> str | None:
        """计算文件 MD5（内置实现，避免外部模块缓存导致旧代码生效）。"""
        if not os.path.isfile(file_path):
            return None
        try:
            md5_obj = hashlib.md5()
            with open(file_path, "rb") as f:
                while chunk := f.read(4096):
                    md5_obj.update(chunk)
            md5_hex = md5_obj.hexdigest()
            if isinstance(md5_hex, str) and len(md5_hex) == 32:
                return md5_hex.lower()
        except Exception as e:
            logger.error(f"[MD5] {file_path} 计算失败: {e}")
        return None

    def _md5_store_path(self) -> str:
        return get_abs_path(chroma_conf["md5_hex_store"])

    def _ensure_md5_store(self) -> None:
        md5_store = self._md5_store_path()
        if not os.path.exists(md5_store):
            open(md5_store, "w", encoding="utf-8").close()

    def _load_md5_set(self) -> set[str]:
        self._ensure_md5_store()
        valid = set()
        with open(self._md5_store_path(), "r", encoding="utf-8") as f:
            for line in f:
                md5 = line.strip().lower()
                if len(md5) == 32 and all(c in "0123456789abcdef" for c in md5):
                    valid.add(md5)
        return valid

    def _save_md5(self, md5_hex: str) -> None:
        md5_hex = str(md5_hex).strip()
        if len(md5_hex) != 32 or not all(c in "0123456789abcdef" for c in md5_hex.lower()):
            raise ValueError(f"无效的 MD5 值: {md5_hex!r}")
        self._ensure_md5_store()
        with open(self._md5_store_path(), "a", encoding="utf-8") as f:
            f.write(md5_hex + "\n")

    def _is_duplicate(self, md5_hex: str) -> bool:
        """检查文件内容是否已入库（MD5 记录 + 向量库元数据双重校验）。"""
        if md5_hex in self._load_md5_set():
            return True

        try:
            docs_data = self.vector_store.get(include=["metadatas"])
            for meta in docs_data.get("metadatas", []):
                if meta and meta.get("file_md5") == md5_hex:
                    return True
        except Exception as e:
            logger.warning(f"[去重检查] 读取向量库元数据失败: {e}")

        return False

    def _load_documents_by_ext(self, file_path: str, ext: str):
        if ext == "txt":
            return text_loader(file_path)
        if ext == "pdf":
            return pdf_loader(file_path)
        if ext == "csv":
            from langchain_community.document_loaders import CSVLoader
            return CSVLoader(file_path=file_path, encoding="utf-8").load()
        return None

    # 核心方法：批量加载data文件夹下的所有文档 → 入库
    def load_document(self):
        allowed_files_path = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"])
        )

        for path in allowed_files_path:
            md5_hex = self._compute_file_md5(path)
            if not md5_hex:
                logger.warning(f"[加载知识库] {path} MD5计算失败，跳过")
                continue

            if self._is_duplicate(md5_hex):
                logger.info(f"[加载知识库] {path} 内容已存在，跳过重复加载")
                continue

            ext = path.split(".")[-1].lower()
            try:
                documents = self._load_documents_by_ext(path, ext)
                if documents is None:
                    logger.warning(f"[加载知识库] {path} 格式不支持，跳过")
                    continue

                if not documents:
                    logger.warning(f"[加载知识库] {path} 无有效文本内容，跳过")
                    continue

                documents = self.add_metadata_to_docs(documents, path, md5_hex)
                split_document = self.splitter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库] {path} 分片后无内容，跳过")
                    continue

                self.vector_store.add_documents(split_document)
                self._save_md5(md5_hex)
                logger.info(f"[加载知识库] {path} 内容加载成功（已绑定元数据）")

            except Exception as e:
                logger.error(f"[加载知识库] {path} 加载失败：{str(e)}", exc_info=True)
                continue

    def ingest_file(self, file_path: str) -> tuple[str, str]:
        """将单个文件写入向量库。返回 (status, message)，status 为 success / duplicate / error。"""
        if not os.path.isfile(file_path):
            return "error", f"文件不存在: {file_path}"

        filename = os.path.basename(file_path)
        ext = file_path.split(".")[-1].lower()
        if ext not in chroma_conf["allow_knowledge_file_type"]:
            allowed = ", ".join(chroma_conf["allow_knowledge_file_type"])
            return "error", f"不支持的文件类型，仅支持: {allowed}"

        md5_hex = self._compute_file_md5(file_path)
        if not md5_hex:
            return "error", f"无法计算文件校验值: {filename}"

        if self._is_duplicate(md5_hex):
            return "duplicate", f"「{filename}」内容重复，已在知识库中，无需重复上传"

        try:
            documents = self._load_documents_by_ext(file_path, ext)
            if documents is None:
                return "error", f"暂不支持的格式: {ext}"

            if not documents:
                return "error", f"「{filename}」无有效文本内容"

            documents = self.add_metadata_to_docs(documents, file_path, md5_hex)
            split_document = self.splitter.split_documents(documents)
            if not split_document:
                return "error", f"「{filename}」分片后无内容"

            self.vector_store.add_documents(split_document)
            self._save_md5(md5_hex)

            logger.info(f"[网页上传] {file_path} 入库成功")
            return "success", f"「{filename}」已加入知识库（{len(split_document)} 个片段）"
        except Exception as e:
            logger.error(f"[网页上传] {file_path} 入库失败: {e}", exc_info=True)
            return "error", f"「{filename}」入库失败: {e}"


# ===================== 测试代码 =====================
if __name__ == '__main__':
    # 1. 创建向量库服务实例
    store = VectorStoreService()
    # 2. 加载所有文档到向量库
    store.load_document()
    # 3. 获取检索器
    retriever = store.get_retriever()
    # 4. 测试查询
    res = retriever.invoke("扫地机器人该怎么保养")
    # 5. 输出结果（含标准格式入库时间元数据）
    for r in res:
        print("文档内容：", r.page_content)
        print("文档元数据：", r.metadata)
        print("-" * 40)