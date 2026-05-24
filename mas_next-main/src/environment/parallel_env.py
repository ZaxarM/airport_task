from .thread_agent import *
from collections import deque
from datetime import timedelta


class Environment_par:
    def __init__(self, agents_ac, agent_stand):
        self.agents_ac = agents_ac
        self.agents_stand = agent_stand
        self.new_agents = deque()
        self.cnt = 0
        self.lock = False
        self.schedule = dict()
        self.fittnes = []

    def fit(self):
        res = 0
        for ag in self.agents_ac:
            res = res + ag.fit()
        res2 = 1000000
        for ag in self.agents_ac:
            res2 = min(res2, ag.fit())
        return res, res2

    def calculate(self, conf_history):
        data = []

        cur = conf_history
        while cur['prev_conf_history'] is not None:
            data.append([cur['time'][0],
                         int(cur['stand'].params['tow_arr'] == 'Y')])
            data.append([cur['time'][0] + timedelta(minutes=15),
                        -int(cur['stand'].params['tow_arr'] == 'Y')])
            data.append([cur['time'][1] - timedelta(minutes=15),
                        int(cur['stand'].params['tow_dep'] == 'Y')])
            data.append([cur['time'][1],
                         -int(cur['stand'].params['tow_dep'] == 'Y')])
            cur = cur['prev_conf_history']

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

        data.sort(key=lambda x: (x[0][0], -x[0][1]))  # по 'time'
        current_sum = 0
        max_sum = -1
        result = {}
        last_time = None
        # упрощённая логика, в любой отрезок не более 18 тягачей, ещё нужно
        # научиться удаляться неиспользуемые тягачи из расписания, пока не
        # готово!
        for e in data:
            current_sum += e[1]
            max_sum = max(max_sum, current_sum)

            if last_time is not None and e[0] != last_time:
                result[(last_time, e[0])] = current_sum
            last_time = e[0].copy()

        if max_sum <= 18:
            self.schedule = result
            return True
        return False

    def optimization(self):
        start_time = time.time()
        is_modify = True
        stop_event = threading.Event()

        threads = []
        for agent in self.agents_ac:
            thread = AgentThread(agent, stop_event)
            thread.start()
            threads.append(thread)
        for agent in self.agents_stand:
            thread = AgentThread(agent, stop_event)
            thread.start()
            threads.append(thread)
        while time.time() - start_time < 300:
            self.cnt += 1
            print('Итерация', self.cnt)
            is_modify = False
            self.fittnes.append(self.fit())
            time.sleep(10)
            for thread in threads:
                if thread.modified:
                    is_modify = True
                    thread.modified = False
        stop_event.set()
        print("END THREADS")
        for thread in threads:
            thread.join()
        return
