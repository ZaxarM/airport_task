from collections import deque
import itertools

from .base_agent import *
from src.object import *


class Aircraft(Agent):
    id_iter = itertools.count()
    id_iter_coal = itertools.count()
    deal_id_iter = itertools.count()

    def __init__(
        self,
        params=None,
        intervals=None,
        agent_ac=None,
        agent_stand=None,
        env=None,
        priorities=None
    ):
        super().__init__(state=None)
        self.id = next(Aircraft.id_iter)
        self.coalition_id = next(Aircraft.id_iter_coal)
        self.agent_ac = agent_ac or []
        self.agent_stand = agent_stand or []
        self.env = env
        self.schedule = {x: None for x in intervals}
        self.priorities = priorities
        self.satisfied = True
        self.lock = False
        self.params = params  # {start_dttm, final_dttm, airport, type}

        # Очередь сделок, максимум 100
        self.deals_queue = deque(maxlen=100)
        self.deals = {}

    def _new_deal(self, initiator, responder, stand, time, changes):
        """
        Создает новую сделку, возвращает deal_id.
        """
        with log_operation("Создание новой сделки", self, extra_params={
            "initiator": initiator.id,
            "responder": responder.id,
            "stand": getattr(stand, 'id', None),
            "time": time,
            "changes": changes
        }):
            deal_id = next(Aircraft.deal_id_iter)
            deal = {
                'id': deal_id,
                'initiator': initiator,
                'responder': responder,
                'stand': stand,
                'time': time,
                'changes': changes
            }
            self.deals_queue.append(deal)
            self.deals[deal_id] = deal
            return deal_id

    def _get_deal(self, deal_id):
        with log_operation("Получение сделки по ID", self, extra_params={"deal_id": deal_id}):
            return self.deals.get(deal_id)

    def fit(self, new_tm=None, stand_params=None):
        with log_operation("Вызов fit", self, extra_params={"new_tm": new_tm, "stand_params": stand_params}):
            if stand_params is None:
                key = next((k for k, v in self.schedule.items() if v is None), None)
                if key is None or self.schedule[key] is None:
                    return -1000000
                stand_params = self.schedule[key].params
            score = find_grade(self.params, stand_params['group'], self.priorities)
            score -= int(stand_params.get('tow_arr') == 'Y')
            score -= int(stand_params.get('tow_dep') == 'Y')
            return score

    def process(self, cnt=None):
        with log_operation("Начало process", self, extra_params={"cnt": cnt, "agent_stand_count": len(self.agent_stand)}):
            super().process()
            if self.lock:
                return
            cnt = cnt or len(self.agent_stand)
            base_score = self.fit()
            for tm in self.schedule.keys():
                for stand in self.agent_stand[:cnt]:
                    new_score = self.fit(tm, stand.params)
                    budget = new_score - base_score
                    if budget > 0:
                        deal_id = self._new_deal(
                            initiator=self,
                            responder=stand,
                            stand=stand,
                            time=tm,
                            changes={'budget': budget}
                        )
                        with log_operation("Отправка PLACE", self, extra_params={"deal_id": deal_id, "budget": budget}):
                            self.send(
                                stand,
                                Event.PLACE,
                                {
                                    'time': tm,
                                    'budget': budget,
                                    'cnt': 0,
                                    'stand': stand,
                                    'deal_id': deal_id
                                }
                            )

    def process_message(self, message):
        event = message.event
        info = message.info
        deal_id = info.get('deal_id')
        with log_operation(f"Обработка события {event}", self, extra_params={"deal_id": deal_id}):

            # Агент уже занял место, предлагаем торг
            if event == Event.ALREADY_PLACED:
                ac = info['ac']
                tm = info['time']
                stand = info['stand']
                loan = info['budget']
                if self.lock:
                    return
                if self.fit() - self.fit(tm, stand.params) < loan:
                    info_out = {
                        'ac': self,
                        'time': tm,
                        'stand': stand,
                        'budget': loan,
                        'cnt': info['cnt'] + 1,
                        'deal_id': deal_id
                    }
                    self.send(ac, Event.BARGAIN, info_out)

            # Переговоры
            elif event == Event.BARGAIN:
                ac = info['ac']
                self.coalition_id = min(ac.coalition_id, self.coalition_id)
                if self.lock or info['cnt'] > 2:
                    return
                loan = info['budget']
                tm_less = find_overlapping_periods(info['time'], self.schedule)[0][0]
                for stand in self.agent_stand:
                    new_score = self.fit(tm_less, stand.params)
                    if new_score - self.fit() < loan:
                        with log_operation("Продолжение PLACE в BARGAIN", self, extra_params={"deal_id": deal_id}):
                            self.send(
                                stand,
                                Event.PLACE,
                                {
                                    'time': tm_less, #???
                                    'ac': self,
                                    'budget': loan - (new_score - self.fit()),
                                    'cnt': info['cnt'],
                                    'stand': stand,
                                    'deal_id': deal_id
                                }
                            )

            # Подтверждаем сделку
            elif event == Event.CONFIRM:
                if deal_id is None:
                    return
                deal = self._get_deal(deal_id)
                if deal is None:
                    return
                # Проверяем выгоду
                if self.fit(info['time'], info['stand'].params) - self.fit() > 0:
                    self.lock = True
                    # Сначала подтверждаем на стороне стенда
                    self.send(deal['responder'], Event.CONFIRM, {'deal_id': deal_id})
                    # Затем инициатору
                    if deal['initiator'] != self:
                        self.send(deal['initiator'], Event.CONFIRM, {'deal_id': deal_id})
                    # Блокировка ресурсов
                    while self.env.lock:
                        pass
                    self.env.lock = True
                    success = self.env.calculate(deal)
                    self.env.lock = False
                    if success:
                        old = self.schedule.get(deal['time'])
                        if old:
                            self.send(old, Event.RELEASE, {'time': deal['time']})
                        self.schedule[deal['time']] = deal['stand']
                        # Окончательное уведомление
                        for party in (deal['initiator'], deal['responder']):
                            self.send(party, Event.UNLOCK, {'success_flg': True, 'deal_id': deal_id, 'time':deal['time']})
                    else:
                        # Отмена
                        for party in (deal['initiator'], deal['responder']):
                            self.send(party, Event.UNLOCK, {'success_flg': False, 'deal_id': deal_id, 'time':deal['time']})
                else:
                    # Не выгодно — отменяем
                    for party in (deal['initiator'], deal['responder']):
                        self.send(party, Event.UNLOCK, {'success_flg': False, 'deal_id': deal_id, 'time':deal['time']})

            # Завершаем сделку
            elif event == Event.UNLOCK:
                if deal_id is None:
                    return
                deal = self._get_deal(deal_id)
                if deal is None:
                    return
                if info.get('success_flg'):
                    self.schedule[deal['time']] = deal['stand']
                self.lock = False
                # Удаляем сделку из словаря, очередь сама почистит старые
                self.deals.pop(deal_id, None)

            # Сброс при отсутствии подтверждения
            elif event == Event.NOCONFIRM:
                self.lock = False
                if deal_id in self.deals:
                    self.deals.pop(deal_id)  # удаляем неуспешную сделку
