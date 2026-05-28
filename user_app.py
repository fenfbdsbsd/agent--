"""
user_app.py — Streamlit 会话状态管理与 ReactAgent 流式调用

提供 app.py 所需的三个函数：
- init_session_state()     初始化会话状态
- reset_conversation()     清空对话历史
- get_stream_response()    使用 ReactAgent 流式生成回复
"""
import streamlit as st
import uuid

from agent.react import ReactAgent


def init_session_state():
    """初始化 Streamlit 会话状态（消息列表、线程 ID、Agent 实例）。"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())[:8]
    if "agent" not in st.session_state:
        st.session_state.agent = ReactAgent(thread_id=st.session_state.thread_id)


def reset_conversation():
    """清空对话历史，重置 thread_id 并重建 Agent 实例。"""
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())[:8]
    st.session_state.agent = ReactAgent(thread_id=st.session_state.thread_id)


def get_stream_response(prompt: str):
    """使用 ReactAgent 流式生成回复。

    Args:
        prompt: 用户输入的文本

    Yields:
        文本块，由 st.write_stream 消费
    """
    agent: ReactAgent = st.session_state.agent
    yield from agent.execute_stream(prompt, thread_id=st.session_state.thread_id)
