"""
vector_app.py — Streamlit 文件上传与 RAG 向量存储客户端

提供 app.py 所需的两个函数：
- ensure_upload_dir()     确保上传目录存在
- handle_upload()         处理用户上传并写入向量库
"""
import os
import streamlit as st

from utils.path_tool import get_abs_path
from utils.config_handler import chroma_conf
from agent.tools.agent_tools import ingest_uploaded_file


def ensure_upload_dir():
    """确保上传目录（data/uploads）存在。"""
    upload_dir = get_abs_path("data/uploads")
    os.makedirs(upload_dir, exist_ok=True)


def _save_uploaded_file(uploaded_file) -> str:
    """将 Streamlit UploadedFile 保存到上传目录，返回完整路径。"""
    upload_dir = get_abs_path("data/uploads")
    os.makedirs(upload_dir, exist_ok=True)

    file_path = os.path.join(upload_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def handle_upload(uploaded_files):
    """处理用户上传的文件，写入向量库并刷新检索器。

    Args:
        uploaded_files: Streamlit file_uploader 返回的文件列表

    Yields:
        (ok: bool, msg: str) 元组，用于 st.success / st.error
    """
    for f in uploaded_files:
        try:
            file_path = _save_uploaded_file(f)
            status, msg = ingest_uploaded_file(file_path)
            ok = status == "success"
            yield ok, msg
        except Exception as e:
            yield False, f"处理文件 [{f.name}] 时出错：{e}"
