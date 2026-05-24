from collections import deque
from datetime import timedelta
from src.message import *


class Environment_seq:
    def __init__(self, agents_ac, agent_stand):
        self.agents_ac = agents_ac
        self.agents_stand = agent_stand
        self.new_agents = deque()
        self.cnt = 0
        self.lock = False
        self.schedule = dict()
        self.fittnes = []

    def fit(self):
        with log_operation("Вызов fit в Environment_seq", self, extra_params={"agents_ac_count": len(self.agents_ac)}):
            res = 0
            for ag in self.agents_ac:
                res = res + ag.fit()
            res2 = 1000000
            for ag in self.agents_ac:
                res2 = min(res2, ag.fit())
            return res, res2

    def calculate(self, conf_history):
        data = []

        for k in self.schedule.keys():
            data.append([k[0], self.schedule[k]])
            data.append([k[1], -self.schedule[k]])

        deal = conf_history
        data.append([deal['time'][0], int(deal['stand'].params['tow_arr'] == 'Y')])
        data.append([deal['time'][0] + timedelta(minutes=15),
                     -int(deal['stand'].params['tow_arr'] == 'Y')])
        data.append([deal['time'][1] - timedelta(minutes=15),
                     int(deal['stand'].params['tow_dep'] == 'Y')])
        data.append([deal['time'][1], -int(deal['stand'].params['tow_dep'] == 'Y')])

        data.sort(key=lambda x: (x[0], -x[1]))  # по 'time'
        current_sum = 0
        max_sum = -1
        result = {}
        last_time = None
        # упрощённая логика, в любой отрезок не более 18 тягачей, ещё нужно
        # научиться удалять неиспользуемые тягачи из расписания, пока не
        # готово!
        for e in data:
            current_sum += e[1]
            max_sum = max(max_sum, current_sum)

            if last_time is not None and e[0] != last_time:
                result[(last_time, e[0])] = current_sum
            last_time = e[0]#.copy()
        #вернуть после корректной реализации удаления тягачей
        #if max_sum <= 18:
        self.schedule = result
        return True
        #return False

    def optimization(self):
        with log_operation("Начало оптимизации", self, extra_params={"agents_ac_count": len(self.agents_ac), "agents_stand_count": len(self.agents_stand)}):
            is_modify = True
            while is_modify:
                self.cnt = self.cnt + 1
                with log_operation("Новая итерация", self, extra_params={"iteration": self.cnt}):
                    print('Итерация ', self.cnt)
                    is_modify = False
                    for agent in self.agents_ac:
                        if agent.satisfied:
                            continue
                        agent.process()
                        if agent.is_modify():
                            is_modify = True
                            agent.modified = False
                    for agent in self.agents_stand:
                        agent.process()
                        if agent.is_modify():
                            is_modify = True
                            agent.modified = False
                    self.fittnes.append(self.fit())
                    if self.cnt > 10:
                        break
                # if len(self.new_agents) > 0: #замена асинхронного триггера, который мониторит появление новых агентов
                #    is_modify = True
                #    agent = self.new_agents.pop()
                #    for i in range(len(self.agents_ac)):
                #        agent.send(self.agents_ac[i], Event.NEWAGENT, {})
