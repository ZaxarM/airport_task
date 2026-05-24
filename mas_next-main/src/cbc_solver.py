import time
import os

os.environ["XDG_CACHE_HOME"] = "/tmp"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import matplotlib.pyplot as plt
from pulp import LpProblem, LpMaximize, LpVariable, lpSum, LpBinary, PULP_CBC_CMD
from src.additional_func import fit
from datetime import datetime, timedelta


def cbc_solver(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config=None,
        time_limit_seconds: int = 60,
        use_neighbor_restrictions: bool = True):
    
    if config is None:
        from src.config import Config
        config = Config()

    timing = {}
    
    # Время создания модели
    model_start = time.time()
    
    # Создание модели
    model = LpProblem("StandAssignment", LpMaximize)
    
    timing['model_creation'] = time.time() - model_start

    num_flights = len(flights)
    num_parking_spots = len(stands)
    max_tugs = config.max_tugs
    time_horizon = timedelta(days=config.time_horizon)
    time_step = timedelta(minutes=config.time_step)
    num_time_steps = int(time_horizon / time_step)
    start_time = datetime.strptime(config.start_date, "%Y-%m-%d %H:%M:%S")
    time_grid = [start_time + i * time_step for i in range(num_time_steps)]

    # Удовлетворенность
    satisfaction = [[fit(f, s, priorities) for s in stands] for f in flights]

    # Штрафы по группам
    group_type_penalties = []
    for f_idx in range(num_flights):
        row = []
        g = next((g for g in airline_groups if g.airline_group_name == flights[f_idx].airline), None)
        for s_idx in range(num_parking_spots):
            p = 0
            if g:
                if g.airline_group_name == "lowcosters" and stands[s_idx].AC_type_name != "МС с телетрапом":
                    p = -5
                elif g.airline_group_name == "cargo" and stands[s_idx].AC_type_name != "Технические МС":
                    p = -5
            row.append(p)
        group_type_penalties.append(row)

    # Время создания переменных
    vars_start = time.time()
    
    # Создание переменных
    x = {}  # основное назначение x[(f,s,t)]
    y = {}  # буксиры y[(f,s,t)]
    for f in range(num_flights):
        flight_start = flights[f].start_time
        flight_end = flights[f].end_time
        for t, t_val in enumerate(time_grid):
            if flight_start <= t_val <= flight_end:
                for s in range(num_parking_spots):
                    x[(f, s, t)] = LpVariable(f"x_{f}_{s}_{t}", 0, 1, LpBinary)
                    y[(f, s, t)] = LpVariable(f"y_{f}_{s}_{t}", 0, 1, LpBinary)
    
    timing['variables_creation'] = time.time() - vars_start

    # Время добавления ограничений
    constraints_start = time.time()
    
    # Ограничения
    # 1. Рейс на одной стоянке в каждый момент
    for f in range(num_flights):
        for t, t_val in enumerate(time_grid):
            relevant_stands = [s for s in range(num_parking_spots) if (f, s, t) in x]
            if relevant_stands:
                model += lpSum(x[(f, s, t)] for s in relevant_stands) == 1

    # 2. Каждая стоянка максимум один рейс
    for s in range(num_parking_spots):
        for t, t_val in enumerate(time_grid):
            relevant_flights = [f for f in range(num_flights) if (f, s, t) in x]
            if relevant_flights:
                model += lpSum(x[(f, s, t)] for f in relevant_flights) <= 1

    # 3. Запрещенные назначения
    for (f_idx, s_idx) in [(i, j) for i, fl in enumerate(flights) for j, st in enumerate(stands)
                           if (st.AC_stand_code, fl.AC_Synchron_code) in prohibited_assignments_data]:
        for t in range(num_time_steps):
            if (f_idx, s_idx, t) in x:
                x[(f_idx, s_idx, t)].upBound = 0

    # 4. Соседние ограничения
    if use_neighbor_restrictions and neighbor_restrictions_data:
        for (f1, s1, f2, s2) in [(i, j, k, l) for i, fl1 in enumerate(flights)
                                 for k, fl2 in enumerate(flights) if i != k
                                 for j, st1 in enumerate(stands) for l, st2 in enumerate(stands)
                                 if (st1.AC_stand_code, st2.AC_stand_code) in neighbor_restrictions_data]:
            for t in range(num_time_steps):
                if (f1, s1, t) in x and (f2, s2, t) in x:
                    model += x[(f1, s1, t)] + x[(f2, s2, t)] <= 1

    # 5. Ограничение буксиров
    for t in range(num_time_steps):
        tug_vars = [y[(f, s, t)] for f in range(num_flights) for s in range(num_parking_spots) if (f, s, t) in y]
        if tug_vars:
            model += lpSum(tug_vars) <= max_tugs

    # 6. Связь буксиров с перемещением
    for f in range(num_flights):
        for s in range(num_parking_spots):
            for t in range(1, num_time_steps):
                if (f, s, t) in y:
                    prev_exists = (f, s, t - 1) in x
                    cur_exists = (f, s, t) in x
                    if prev_exists and cur_exists:
                        model += y[(f, s, t)] >= x[(f, s, t - 1)] - x[(f, s, t)]
                        model += y[(f, s, t)] >= x[(f, s, t)] - x[(f, s, t - 1)]
                    elif prev_exists and not cur_exists:
                        model += y[(f, s, t)] >= x[(f, s, t - 1)]
                    elif cur_exists and not prev_exists:
                        model += y[(f, s, t)] >= x[(f, s, t)]
    
    timing['constraints_creation'] = time.time() - constraints_start

    # Целевая функция
    obj_terms = []
    for (f, s, t), var in x.items():
        obj_terms.append(float(satisfaction[f][s]) * var)
        obj_terms.append(float(group_type_penalties[f][s]) * var)
    for var in y.values():
        obj_terms.append(-0.1 * var)
    model += lpSum(obj_terms)

    # Время решения
    solve_start = time.time()
    
    # Оптимизация
    model.solve(PULP_CBC_CMD(msg=1, timeLimit=time_limit_seconds))
    
    timing['solving'] = time.time() - solve_start

    # Общее время
    timing['total'] = time.time() - model_start

    print("\nСтатистика по времени:")
    print(f"Создание модели: {timing['model_creation']:.2f} сек")
    print(f"Создание переменных: {timing['variables_creation']:.2f} сек")
    print(f"Создание ограничений: {timing['constraints_creation']:.2f} сек")
    print(f"Решение: {timing['solving']:.2f} сек")
    print(f"Общее время: {timing['total']:.2f} сек")

    # Визуализация
    visualize_cbc_results(flights, stands, x, time_grid, config, kk, model)

    status = "optimal" if model.status == 1 else "suboptimal"
    objective = model.objective.value() if hasattr(model.objective, 'value') else None

    return {'status': status, 'objective_value': objective, 'timing': timing}


def visualize_cbc_results(flights, stands, x, time_grid, config, kk, model):
    if model.status != 1:
        print("Решение ещё не найдено, визуализация невозможна")
        return

    num_parking_spots = len(stands)
    schedule = {spot: [] for spot in range(num_parking_spots)}

    for key, var in x.items():
        try:
            val = var.varValue
        except Exception:
            val = 0
        if val and val > 0.5:
            f, s, t = key
            schedule[s].append((time_grid[t], f))

    colormap = plt.cm.get_cmap(config.plot.colormap, kk)
    fig, ax = plt.subplots(
        figsize=(config.plot.figure_size.width, config.plot.figure_size.height)
    )

    for spot, flights_list in schedule.items():
        flights_list = sorted(flights_list, key=lambda x: x[0])
        for start_time, flight_id in flights_list:
            end_time = start_time + timedelta(minutes=config.time_step)
            color = colormap(flight_id % kk)
            ax.barh(
                spot,
                (end_time - start_time).total_seconds() / 3600,
                left=(start_time - time_grid[0]).total_seconds() / 3600,
                color=color,
                edgecolor="black",
            )

    ax.set_xlabel("Time (Hours from Start)")
    ax.set_ylabel("Parking Spots")
    ax.set_title("CBC Flight Schedule")
    ax.grid(True, axis="x", linestyle="--", alpha=config.plot.grid_alpha)
    plt.show()
