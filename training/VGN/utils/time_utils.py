#utils/time_utils.py
import time

class TimeTracker:
    def __init__(self, max_iters):
        self.start_time = time.time()
        self.max_iters = max_iters

    def get_eta(self, current_iter):
        now = time.time()
        elapsed = now - self.start_time

        done = current_iter + 1
        left = self.max_iters - done

        avg_iter_time = elapsed / max(1, done)
        eta_sec = avg_iter_time * left

        h = int(eta_sec // 3600)
        m = int((eta_sec % 3600) // 60)
        return f"{h}h {m}m"
