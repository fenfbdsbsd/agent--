Set WshShell = CreateObject("WScript.Shell")
WshShell.Run "D:\Aanconda\envs\env_agent\python.exe -m streamlit run app.py --server.port 8522 --server.fileWatcherType none", 0, False