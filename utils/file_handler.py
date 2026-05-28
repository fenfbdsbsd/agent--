import os
import hashlib
from utils.logger_handler import logger
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader,TextLoader


def get_file_hex(file_path:str):
    if not os.path.exists(file_path):
        logger.error(f"[md5 file]{file_path}不存在")
        return
    
    if not os.path.isfile(file_path):
        logger.error(f"[md5 file]{file_path}不是文件")
        return
    
    MD5_obj=hashlib.md5()
    chunk_size=4096
    try:
        with open(file_path,'rb')as f:
            while chunk:=f.read(chunk_size):
                MD5_obj.update(chunk)
        md5_hex = MD5_obj.hexdigest()
        if not isinstance(md5_hex, str) or len(md5_hex) != 32:
            logger.error(f"{file_path} md5 结果异常: {md5_hex}")
            return
        return md5_hex
    except Exception as e:
        logger.error(f"{file_path}md5计算失败,{str(e)}")






def listdir_with_allowed_type(path:str,allowed_typed:tuple[str]):
    file=[]
    if not os.path.isdir(path):
        logger.error(f"{path}不是文件夹")
        return allowed_typed
    for f in os.listdir(path):
        if f.endswith(allowed_typed):
            file.append(os.path.join(path,f))

    return tuple(file)




def pdf_loader(file_path:str,passward=None):
    return PyPDFLoader(file_path,passward).load()


def text_loader(file_path:str):
    return TextLoader(file_path,encoding='utf-8').load()