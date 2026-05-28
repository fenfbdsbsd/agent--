from utils.config_handler import prompt_conf
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


def load_system_prompts():
    try:
        system_prompts_path = get_abs_path(prompt_conf['main_prompt_path'])
    except Exception as e:
        logger.error(f"[load_system_prompts]没有main_prompt_path")
        raise e

    try:
        # 读取内容，而不是返回文件对象
        with open(system_prompts_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        logger.error(f"[load_system_prompts]解析系统提示词出错{str(e)}")
        raise e


def load_rag_prompts():
    try:
        rag_prompts_path = get_abs_path(prompt_conf['rag_summarize_prompt_path'])
    except Exception as e:
        logger.error(f"[load_rag_prompts]没有rag_summarize_prompt_path")
        raise e

    try:
        with open(rag_prompts_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        logger.error(f"[rag_summarize_prompt_path]解析rag提示词出错{str(e)}")
        raise e


def load_report_prompts():
    try:
        report_prompts_path = get_abs_path(prompt_conf['report_prompt_path'])
    except Exception as e:
        logger.error(f"[load_report_prompts]没有report_prompt_path")
        raise e

    try:
        # 这里改成读取文本
        with open(report_prompts_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        logger.error(f"[load_system_prompts]解析report提示词出错{str(e)}")
        raise e


if __name__ == "__main__":
    print(load_system_prompts())