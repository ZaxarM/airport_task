from .aircraft import *


class Stand(Agent):

    id_iter = itertools.count()

    def __init__(self, params=None, env=None):
        super().__init__(state=None)
        self.id = next(Stand.id_iter)
        self.coalition_id = next(Aircraft.id_iter_coal)
        self.params = params
        self.lock = False
        self.env = env
        self.schedule = dict()

    def fit(self, time):
        # надо будет учитывать расчёт фрагментации относительно schedule и
        # добавлять штраф в бюджет (в ивенте PLACE)
        return 0

    def process_message(self, message):
        with log_operation("Stand process_message вызов", self, extra_params={"message_event": message.event}):
            if message.event == Event.PLACE:
                self.modified = True
                if self.lock:
                    # self.message_queue.appendleft(message)
                    return
                with log_operation("Обработка события PLACE", self, extra_params={"message_info": message.info}):
                    tm_less = find_overlapping_periods(
                        message.info['time'],
                        self.schedule)  # return list in future unloc
                    if len(tm_less) == 0:
                        #print("CAN PLACE")
                        self.lock = True
                        self.send(message.from_agent, Event.CONFIRM, message.info)
                        return
                    else:
                        ac = tm_less[0][1]
                        tm_less = tm_less[0][0]
                        self.send(message.from_agent,
                                Event.ALREADY_PLACED,
                                {'ac': ac,
                                'time': message.info['time'],
                                    'budget': message.info['budget'] - self.fit(message.info['time']),
                                    'stand': self,
                                    'history': message,
                                    'cnt': message.info['cnt']})

            if message.event == Event.CONFIRM:
                with log_operation("Обработка события CONFIRM", self, extra_params={"message_info": message.info}):
                    self.lock = True

            if message.event == Event.UNLOCK:
                with log_operation("Обработка события UNLOCK", self, extra_params={"message_info": message.info}):
                    if message.info['success_flg']:
                        self.coalition_id = min(
                            message.from_agent.coalition_id, self.coalition_id)
                        
                        #conf_history = message.info['conf_history']
                        #здесь берётся промежуток текущего ас, а должно быть прошлого
                        #print(message.info)
                        tim = message.info['time']
                        acc = message.from_agent

                        
                        #print(conf_history)
                        tm_less = find_overlapping_periods(
                            tim, self.schedule)
                        print(tm_less, tim)
                        if len(tm_less) != 0:
                            self.schedule.pop(tm_less[0][0])
                        #self.schedule[conf_history['time']] = conf_history['ac']
                        self.schedule[tim] = acc
                    self.lock = False

            if message.event == Event.RELEASE:
                with log_operation("Обработка события RELEASE", self, extra_params={"message_info": message.info}):
                    tm_less = find_overlapping_periods(
                        message.info['time'], self.schedule)
                    #print(message.info['time'])
                    #print(self.schedule)
                    #print(tm_less)
                    self.schedule.pop(tm_less[0][0])
                    #print(self.schedule)
            return
