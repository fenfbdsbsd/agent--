from abc import ABC, abstractmethod
from typing import Optional
from langchain_community.embeddings import DashScopeEmbeddings  # 修复
from langchain_community.chat_models import ChatTongyi
from langchain_core.language_models.chat_models import BaseChatModel
from utils.config_handler import rag_conf
from langchain_core.embeddings import Embeddings


class BaseModelFactory(ABC):
    @abstractmethod
    def generate(self) -> Optional[Embeddings | BaseChatModel]:  # 修复方法名
        pass


class ChatModelFactory(BaseModelFactory):
    def generate(self):  # 方法名统一
        return ChatTongyi(
            model=rag_conf['chat_model_name'],
            
        )


class EmbeddingModelFactory(BaseModelFactory):
    def generate(self):  # 方法名统一
        return DashScopeEmbeddings(  # 修复类名
            model=rag_conf['embedding_model_name'],
            
        )


# 最终模型实例
chat_model = ChatModelFactory().generate()
embedding_model = EmbeddingModelFactory().generate()