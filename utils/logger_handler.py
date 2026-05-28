import os
import logging
import sys
from utils.path_tool import get_abs_path
from datetime import datetime

# Windows 控制台默认 GBK，日志含 emoji/特殊字符时会报错
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if _stream is not None and hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

# 日志根目录
LOG_ROOT = get_abs_path("logs")
os.makedirs(LOG_ROOT, exist_ok=True)

# 日志格式定义
DEFAULT_LOG_FORMAT = logging.Formatter(
    '%(asctime)s-%(name)s-%(levelname)s-%(filename)s-%(lineno)s-%(message)s'
)

def get_logger(
        name: str = 'agent',
        console_level: int = logging.INFO,  # 修复：大写常量
        file_level: int = logging.DEBUG,    # 修复：大写常量
        log_file=None
) -> logging.Logger:
    logger = logging.getLogger(name=name)
    logger.setLevel(logging.DEBUG)  # 修复：大写常量
    
    # 如果已经有处理器，直接返回（避免重复添加）
    if logger.handlers:
        return logger
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)
    console_handler.setLevel(console_level)
    logger.addHandler(console_handler)

    # 文件处理器
    if not log_file:
        # 修复：os.path.join 拼写错误
        log_file = os.path.join(LOG_ROOT, f'{name}_{datetime.now().strftime("%Y%m%d")}.log')
    
    file_handler = logging.FileHandler(log_file, encoding='utf-8')  # 添加 utf-8 编码，防止中文乱码
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)
    file_handler.setLevel(file_level)
    logger.addHandler(file_handler)
    
    return logger

# 创建全局 logger
logger = get_logger()

if __name__ == "__main__":
    logger.info('信息日志')
    logger.error('错误日志')
    logger.debug('调试日志')


    