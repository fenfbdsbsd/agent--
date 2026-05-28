# 1. 导入函数
import os
def get_project_root() -> str:
    """
    获取工程所在的根目录
    :return: 字符串根目录
    """
    # 1. 获取当前文件的绝对路径（比如 /Users/xxx/project/main.py）
    current_file = os.path.abspath(__file__)  
    # 2. 取当前文件所在的文件夹路径（比如 /Users/xxx/project）
    current_dir = os.path.dirname(current_file)  
    # 3. 再取上一级目录，作为工程根目录（比如 /Users/xxx）
    # 注：这里假设当前脚本在工程的子目录，根目录是上一级
    project_root = os.path.dirname(current_dir)  

    return project_root


def get_abs_path(relative_path: str) -> str:
    """
    传递相对路径，得到绝对路径
    :param relative_path: 相对路径
    :return: 绝对路径
    """
    # 先拿到工程根目录
    project_root = get_project_root()
    # 拼接根目录与相对路径，生成完整绝对路径
    return os.path.join(project_root, relative_path)
# 2. 读取文件（任意系统都能跑！）
if __name__ == "__main__":
    # 相对路径：从工程根目录出发找data/test.txt
    txt_path = get_abs_path("data/test.txt")
    print(txt_path)
    