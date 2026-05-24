from datetime import timedelta
import threading
import time


class AgentThread(threading.Thread):
    def __init__(self, agent, stop_event):
        super().__init__()
        self.agent = agent
        self.stop_event = stop_event
        self.modified = False

    def run(self):
        while not self.stop_event.is_set():
            self.agent.process()
            if self.agent.is_modify():
                self.modified = True
                self.agent.modified = False
        return
