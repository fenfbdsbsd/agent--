import time
import streamlit as st

from user_app import init_session_state, reset_conversation, get_stream_response
from vector_app import ensure_upload_dir, handle_upload

st.set_page_config(page_title="智扫通智能客服", page_icon="🤘", layout="wide")

# 初始化
ensure_upload_dir()
init_session_state()

# ========== 侧边栏 ==========
with st.sidebar:
    st.header("知识库管理")
    st.caption("支持 txt、pdf、csv，上传后自动向量化，可用于问答检索。")

    uploaded_files = st.file_uploader(
        "选择文档",
        type=["txt", "pdf", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button("上传到知识库", use_container_width=True, type="primary"):
        if not uploaded_files:
            st.warning("请先选择至少一个文件")
        else:
            with st.spinner("正在解析并写入向量库..."):
                for ok, msg in handle_upload(uploaded_files):
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)  # 修复：失败用 error 更合理

    st.divider()
    st.subheader("对话设置")
    if st.button("清空对话", use_container_width=True):
        reset_conversation()
        st.rerun()

    st.caption(f"会话 ID: {st.session_state.thread_id}")

# ========== 主聊天区 ==========
st.title("智扫通机器人智能客服")
st.caption("上传文档 · 智能问答 · 基于 RAG 知识库")

# 渲染历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 输入框
prompt = st.chat_input("输入你的问题，例如：扫地机器人怎么保养？")

if prompt:
    # 先把用户问题加入历史
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 立即渲染用户消息
    with st.chat_message("user"):
        st.markdown(prompt)

    # 助手回复
    with st.chat_message("assistant"):
        response_chunks = []

        # 流式输出函数（修复：去掉多余字符延迟，避免卡顿）
        def stream_response():
            for chunk in get_stream_response(prompt):
                response_chunks.append(chunk)
                yield chunk  # 直接返回 chunk，不要逐字 sleep，会严重卡顿

        # 流式输出（去掉 spinner，否则会遮挡流式打字）
        full_reply = st.write_stream(stream_response)

    # 把完整回复存入会话
    st.session_state.messages.append({"role": "assistant", "content": full_reply})
    
    # 移除最后一行 st.rerun()！这是最大的坑
    # st.rerun()