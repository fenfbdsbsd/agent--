import subprocess, sys, os, signal
os.chdir("D:/Aanconda/agent项目")
proc = subprocess.Popen(
    [sys.executable, "-m", "streamlit", "run", "app.py",
     "--server.port", "8528", "--server.fileWatcherType", "none"],
    stdout=open("streamlit.log","w",encoding="utf-8"),
    stderr=subprocess.STDOUT
)
# Just wait
proc.wait()