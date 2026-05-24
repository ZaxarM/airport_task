from .loading import *
from .additional_func import *
import matplotlib.pyplot as plt
# from datetime import datetime, timedelta
from ortools.sat.python import cp_model
# from .dataclass import *


# @dataclass
# class Config:
#     """Параметры конфигурации для оптимизации расписания полетов.
    
#     Атрибуты:
#         MAX_TUGS (int): Максимальное количество доступных тягачей в любой момент времени
#         TUG_DURATION (timedelta): Продолжительность работы тягача
#         TIME_HORIZON (timedelta): Общий период планирования
#         TIME_STEP (timedelta): Временная гранулярность для планирования
#         START_TIME (datetime): Время начала периода планирования
#     """
#     MAX_TUGS: int = 30
#     TUG_DURATION: timedelta = timedelta(minutes=10)
#     TIME_HORIZON: timedelta = timedelta(days=3)
#     TIME_STEP: timedelta = timedelta(minutes=15)
#     START_TIME: datetime = datetime.strptime("08/21/2023 00:00:00", "%m/%d/%Y %H:%M:%S")

class FlightScheduler:
    """Оптимизация расписания полетов с использованием CP-SAT решателя.
    
    Класс управляет оптимизацией назначения парковочных мест для самолетов с учетом
    различных ограничений, таких как доступность стоянок, использование тягачей
    и ограничения по соседним стоянкам.
    
    Аргументы:
        flights (List): Список объектов рейсов с атрибутами start_time и end_time
        stands (List): Список объектов стоянок с атрибутом AC_stand_code
        priorities (Dict): Словарь, сопоставляющий пары (код_стоянки, код_рейса) со значением приоритета
        prohibited_assignments (Set[Tuple]): Множество запрещенных комбинаций (стоянка, рейс)
        neighbor_restrictions (Set[Tuple]): Множество ограничений для соседних стоянок
        config (Config): Объект конфигурации с параметрами планирования
    """
    def __init__(
            self,
            flights,#: List,
            stands,#: List,
            priorities,#: Dict,
            prohibited_assignments,#: Set[Tuple],
            neighbor_restrictions,#: Set[Tuple],
            config):
        """Инициализация планировщика полетов с входными данными и конфигурацией."""
        self.flights = flights
        self.stands = stands
        self.priorities = priorities
        self.prohibited_assignments = prohibited_assignments
        self.neighbor_restrictions = neighbor_restrictions
        self.config = config
        
        self.num_flights = len(flights)
        self.num_stands = len(stands)
        self.num_time_steps = int(self.config.TIME_HORIZON / self.config.TIME_STEP)
        
        self.time_grid = [
            self.config.START_TIME + i * self.config.TIME_STEP 
            for i in range(self.num_time_steps)
        ]
        
        self.model = cp_model.CpModel()
        self._initialize_variables()

    def _initialize_variables(self):
        """Инициализация переменных модели CP-SAT.
        
        Создает два набора булевых переменных:
        1. assignment[flight][spot][time] - назначен ли рейс на стоянку в данное время
        2. tug_usage[flight][spot][time] - используется ли тягач для рейса на стоянке в данное время
        """
        self.assignment = [
            [[self.model.NewBoolVar(f'flight_{f}_spot_{s}_time_{t}') 
              for t in range(self.num_time_steps)]
             for s in range(self.num_stands)]
            for f in range(self.num_flights)
        ]
        
        self.tug_usage = [
            [[self.model.NewBoolVar(f'tug_flight_{f}_spot_{s}_time_{t}')
              for t in range(self.num_time_steps)]
             for s in range(self.num_stands)]
            for f in range(self.num_flights)
        ]

    def _add_time_constraints(self):
        """Добавление временных ограничений в модель.
        
        Обеспечивает:
        1. Рейсы могут быть назначены только в период между прибытием и отправлением
        2. Каждый рейс должен быть назначен ровно на одну стоянку в течение своего временного окна
        """
        for flight in range(self.num_flights):
            for t in range(self.num_time_steps):
                if (self.time_grid[t] < self.flights[flight].start_time or 
                    self.time_grid[t] > self.flights[flight].end_time):
                    for spot in range(self.num_stands):
                        self.model.Add(self.assignment[flight][spot][t] == 0)
                else:
                    self.model.Add(sum(self.assignment[flight][spot][t] 
                                     for spot in range(self.num_stands)) == 1)
                    
    def _add_stand_constraints(self):
        """Добавление ограничений по стоянкам в модель.
        
        Обеспечивает:
        1. Каждая стоянка может принимать не более одного самолета в любой момент времени
        2. Учитывает запрещенные назначения и ограничения по соседним стоянкам
        """
        for spot in range(self.num_stands):
            for t in range(self.num_time_steps):
                self.model.Add(sum(self.assignment[flight][spot][t] 
                                 for flight in range(self.num_flights)) <= 1)

    def _add_tug_constraints(self):
        """Добавление ограничений по использованию тягачей в модель.
        
        Обеспечивает:
        1. Общее количество активных тягачей не превышает MAX_TUGS
        2. Отслеживает использование тягачей при перемещении самолетов
        """
        for t in range(self.num_time_steps):
            active_tug_count = []
            for flight in range(self.num_flights):
                for spot in range(self.num_stands):
                    if (self.flights[flight].start_time <= self.time_grid[t] < 
                        self.flights[flight].start_time + self.config.TUG_DURATION):
                        active_tug_count.append(self.tug_usage[flight][spot][t])
            if active_tug_count:
                self.model.Add(sum(active_tug_count) <= self.config.MAX_TUGS)

    def solve(self):
        """Построение и решение оптимизационной модели.
        
        Возвращает:
            Dict: Решение, содержащее расписание, использование тягачей и значение целевой функции
            None: Если допустимое решение не найдено
        """
        self._add_time_constraints()
        self._add_stand_constraints()
        self._add_tug_constraints()
        
        satisfaction = [[self.fit(flight, stand) for stand in self.stands] 
                       for flight in self.flights]
        
        self.model.Maximize(sum(
            satisfaction[flight][spot] * self.assignment[flight][spot][t] - 
            0.1 * self.tug_usage[flight][spot][t]
            for flight in range(self.num_flights)
            for spot in range(self.num_stands)
            for t in range(self.num_time_steps)
        ))
        
        solver = cp_model.CpSolver()
        status = solver.Solve(self.model)
        
        if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            return self._process_solution(solver)
        return None

    def _process_solution(self, solver):
        """Обработка результатов решателя в структурированное решение.
        
        Аргументы:
            solver: Экземпляр CP-SAT решателя с решением
            
        Возвращает:
            Словарь, содержащий:
                - schedule: Словарь, сопоставляющий стоянки с назначенными рейсами
                - tugs: Список количества используемых тягачей во времени
                - tugs_t: Список соответствующих временных точек
                - objective_value: Итоговое значение целевой функции
        """
        schedule = {spot: [] for spot in range(self.num_stands)}
        tugs = []
        tugs_t = []
        
        for t in range(self.num_time_steps):
            cur_tug = 0
            for flight in range(self.num_flights):
                for spot in range(self.num_stands):
                    if solver.BooleanValue(self.assignment[flight][spot][t]):
                        schedule[spot].append((self.time_grid[t], flight))
                    if solver.BooleanValue(self.tug_usage[flight][spot][t]):
                        cur_tug += 1
                        
            if (self.time_grid[t] >= self.flights[0].start_time and 
                self.time_grid[t] <= max(f.end_time for f in self.flights)):
                tugs.append(cur_tug)
                tugs_t.append(
                    (self.config.START_TIME - self.flights[0].start_time + 
                     t * self.config.TIME_STEP).total_seconds() / 3600
                )
                
        return {
            'schedule': schedule,
            'tugs': tugs,
            'tugs_t': tugs_t,
            'objective_value': solver.ObjectiveValue()
        }

    def visualize_solution(self, solution):
        """Визуализация решения расписания.
        
        Создает график, показывающий:
        1. Назначения рейсов на стоянки во времени (горизонтальные полосы)
        2. Использование тягачей во времени (линейный график)
        
        Аргументы:
            solution (Dict): Словарь решения из метода solve()
        """
        schedule = solution['schedule']
        tugs = solution['tugs']
        tugs_t = solution['tugs_t']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        colormap = plt.cm.get_cmap('tab20', self.num_flights)
        
        color_map = {}
        handles = []
        for spot, flights in schedule.items():
            flights = sorted(flights, key=lambda x: x[0])
            for i in range(1, len(flights) + 1):
                start_time, flight_id = flights[i - 1]
                end_time = start_time + self.config.TIME_STEP
                color = colormap(flight_id % self.num_flights)
                
                if color not in color_map:
                    color_map[color] = f"Рейс {flight_id}"
                    handle = plt.Line2D([0], [0], marker='o', color='w',
                                      markerfacecolor=color, markersize=10,
                                      label=color_map[color])
                    handles.append(handle)
                    
                ax.barh(spot,
                       (end_time - start_time).total_seconds() / 3600,
                       left=(start_time - self.flights[0].start_time).total_seconds() / 3600,
                       color=color,
                       edgecolor="black")
        
        ax2 = ax.twinx()
        ax2.plot(tugs_t, tugs, color='black')
        
        ax.set_xlabel("Время (часы от начала)", fontsize=12)
        ax.set_ylabel("Стоянки", fontsize=12)
        ax2.set_ylabel('Использование тягачей', fontsize=12)
        ax.set_title("Визуализация расписания полетов", fontsize=14)
        ax.grid(True, axis="x", linestyle="-", alpha=0.7)
        ax.legend(handles, [h.get_label() for h in handles],
                 loc="upper right", title="Рейсы")
        
        plt.show()

    def fit(self, flight, stand) -> float:
        """Расчет оценки удовлетворенности для пары рейс-стоянка.
        
        Аргументы:
            flight: Объект рейса с атрибутом AC_Synchron_code
            stand: Объект стоянки с атрибутом AC_stand_code
            
        Возвращает:
            float: Оценка приоритета/удовлетворенности для назначения
        """
        return self.priorities.get((stand.AC_stand_code, 
                                  flight.AC_Synchron_code), 0.0)


# MOVING_TIME = 1

# def can_park(aircraft_type: str, parking_type: str) -> bool:
#     if aircraft_type == 'small':
#         return True
#     if aircraft_type == 'medium':
#         return parking_type in ['small', 'medium', 'large']
#     if aircraft_type == 'large':
#         return parking_type in ['medium', 'large']#== 'large'
#     return False

# def solve_parking_assignment():
#     model = cp_model.CpModel()
    
#     # Создаем временные точки
#     time_points = sorted(list(set(
#         [flight.arrival_time for flight in flights.values()] +
#         [flight.departure_time for flight in flights.values()]
#     )))
    
#     # Создаем булевы переменные назначения и перемещений
#     x = {}
#     moves = {}
    
#     for f in flights:
#         x[f] = {}
#         moves[f] = {}
#         for p in parking_places:
#             if can_park(flights[f].type_aircraft, parking_places[p].type_parking_place):
#                 x[f][p] = {}
#                 for t in range(len(time_points)-1):
#                     x[f][p][t] = model.NewBoolVar(f'x_{f}_{p}_{t}')
        
#         for t in range(len(time_points)-1):
#             moves[f][t] = model.NewBoolVar(f'move_{f}_{t}')
    
#     # Ограничения на перемещения
#     for f in flights:
#         flight = flights[f]
#         compatible_places = [p for p in parking_places 
#                            if can_park(flight.type_aircraft, 
#                                      parking_places[p].type_parking_place)]
        
#         for t in range(len(time_points)-2):
#             # Определяем перемещение
#             for p1 in compatible_places:
#                 for p2 in compatible_places:
#                     if p1 != p2:
#                         model.Add(moves[f][t] == 1).OnlyEnforceIf([
#                             x[f][p1][t], x[f][p2][t+1]
#                         ])
            
#             # Во время перемещения самолет не может быть припаркован
#             for dt in range(1, min(MOVING_TIME, len(time_points)-t-1)):
#                 for p in compatible_places:
#                     model.Add(x[f][p][t+dt] == 0).OnlyEnforceIf(moves[f][t])
            
#             # Находим индекс времени отправления
#             departure_idx = None
#             for i, time in enumerate(time_points):
#                 if time == flight.departure_time:
#                     departure_idx = i
#                     break
            
#             if departure_idx is not None:
#                 # Запрещаем перемещения в последние MOVING_TIME единиц времени перед отправлением
#                 for dt in range(max(0, departure_idx - MOVING_TIME), departure_idx):
#                     model.Add(moves[f][dt] == 0)
    
#     # Ограничение: самолет должен быть где-то припаркован или в процессе перемещения
#     for f in flights:
#         flight = flights[f]
#         compatible_places = [p for p in parking_places 
#                            if can_park(flight.type_aircraft, 
#                                      parking_places[p].type_parking_place)]
        
#         for t in range(len(time_points)-1):
#             if (time_points[t] >= flight.arrival_time and 
#                 time_points[t] < flight.departure_time):
#                 model.Add(sum(x[f][p][t] for p in compatible_places) + moves[f][t] == 1)
    
#     # Ограничение: на одном месте в один момент может быть только один самолет
#     for p in parking_places:
#         for t in range(len(time_points)-1):
#             compatible_flights = [f for f in flights 
#                                if can_park(flights[f].type_aircraft, 
#                                          parking_places[p].type_parking_place)]
#             if compatible_flights:
#                 model.Add(sum(x[f][p][t] for f in compatible_flights) <= 1)
    
#     # Решаем модель
#     solver = cp_model.CpSolver()
#     status = solver.Solve(model)
    
#     if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
#         print("\nНайдено решение:")
#         for f in sorted(flights.keys()):
#             print(f"\nРейс {f} (тип: {flights[f].type_aircraft}):")
#             print(f"Прибытие: {flights[f].arrival_time}, Отправление: {flights[f].departure_time}")
            
#             current_place = None
#             for t in range(len(time_points)-1):
#                 if t in moves[f] and solver.Value(moves[f][t]) == 1:
#                     print(f"Время {time_points[t]}: начало перемещения")
#                     continue
                
#                 compatible_places = [p for p in parking_places 
#                                   if can_park(flights[f].type_aircraft, 
#                                             parking_places[p].type_parking_place)]
#                 for p in compatible_places:
#                     if p in x[f] and t in x[f][p] and solver.Value(x[f][p][t]) == 1:
#                         if current_place != p:
#                             print(f"Время {time_points[t]}: на месте {p} "
#                                   f"(тип места: {parking_places[p].type_parking_place})")
#                             current_place = p
#     else:
#         print("Решение не найдено")

# solve_parking_assignment()