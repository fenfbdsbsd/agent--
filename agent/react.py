import os
import sqlite3

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.tools.agent_tools import (
    fetch_external_data,
    fill_context_for_report,
    get_current_month,
    get_user_id,
    get_user_location,
    get_weather,
    rag_summarize,
)
from agent.tools.middle_ware import log_before_model, monitor_tool, report_prompt_switch
from model.factory import chat_model
from utils.path_tool import get_abs_path


class ReactAgent:
    def __init__(self, thread_id: str = "default"):
        self.thread_id = thread_id

        db_path = get_abs_path("resources/checkpoint.db")
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.connection = sqlite3.connect(db_path, check_same_thread=False)
        self.checkpointer = SqliteSaver(self.connection)
        self.checkpointer.setup()

        self.llm = chat_model
        self.tools = [
            rag_summarize,
            get_weather,
            get_user_location,
            get_user_id,
            get_current_month,
            fetch_external_data,
            fill_context_for_report,
        ]

        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            middleware=[
                SummarizationMiddleware(
                    model=chat_model,
                    trigger=("messages", 20),
                    keep=("messages", 20),
                ),
                monitor_tool,
                log_before_model,
                report_prompt_switch,
            ],
            checkpointer=self.checkpointer,
        )

    def execute_stream(self, prompt: str, thread_id: str | None = None):
        config = {"configurable": {"thread_id": thread_id or self.thread_id}}
        last_content = ""

        for chunk in self.agent.stream(
            {"messages": [{"role": "user", "content": prompt}]},
            config,
            stream_mode="updates",
        ):
            items = chunk.get("data", chunk) if chunk.get("type") == "updates" else chunk
            if not isinstance(items, dict):
                continue

            for data in items.values():
                if not data or "messages" not in data:
                    continue

                content = data["messages"][-1].content
                if not content or not isinstance(content, str):
                    continue

                if content != last_content:
                    if content.startswith(last_content):
                        yield content[len(last_content):]
                    else:
                        yield content
                    last_content = content


if __name__ == "__main__":
    agent_inst = ReactAgent(thread_id="thread_id4")

    for chunk in agent_inst.execute_stream("扫地机器人怎么保养?"):
        print(chunk, end="", flush=True)
    print()
