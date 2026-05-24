from collections import deque
import pandas as pd
import itertools
from random import sample
from src.message import *


class Agent:
    def __init__(self, state=None, budget=1000):
        self.budget = budget
        self.state = state  # пока не используется
        self.message_queue = deque()
        self.modified = False

    def fit(self):
        # заглушка, будет переопределяться в наследниках
        return f(self.state)

    def send(self, to_agent, event, info):
        with log_operation("Отправка сообщения", self, extra_params={"to": to_agent.__class__.__name__, "event": event, "info": info}):
            if self.budget > 0:
                message = Message(
                    event=event,
                    from_agent=self,
                    to_agent=to_agent,
                    info=info)
                to_agent.add_message(message)
                self.budget -= 1

    def process(self, cnt=None):
        with log_operation("Начало process", self, extra_params={"queue_length": len(self.message_queue)}):
            if cnt is None:
                cnt = len(self.message_queue)
            cnt = min(len(self.message_queue), cnt)

            for _ in range(cnt):
                top = self.message_queue.pop()
                # if type(self) is Aircraft:
                #    st = 'Aircraft'
                # else:
                #    st = 'Stand'
                with log_operation("Обработка сообщения", self, extra_params={"event": top.event}):
                    top.to_agent.process_message(top)

    def add_message(self, message):
        self.message_queue.appendleft(message)

    def is_modify(self):
        return self.modified

    def add_budget(self, additional_budget):
        self.budget += additional_budget
