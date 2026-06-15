#utils/logger.py
from pathlib import Path

class Logger:
    def __init__(self, log_dir):
        self.log_file = open(Path(log_dir) / "train.log", "a")

    def log(self, msg):
        print(msg)
        self.log_file.write(msg + "\n")
        self.log_file.flush()

    def close(self):
        self.log_file.close()
