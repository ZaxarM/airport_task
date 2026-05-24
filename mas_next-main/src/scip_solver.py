
import time
import os
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta
from typing import Dict, Optional

os.environ["XDG_CACHE_HOME"] = "/tmp"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import matplotlib.pyplot as plt
from src.config import Config
from src.additional_func import fit

try:
    from pyscipopt import Model, quicksum
    SCIP_AVAILABLE = True
except ImportError:
    SCIP_AVAILABLE = False


def _set_scip_param_safe(model, name: str, value, applied_params: Dict[str, object]) -> None:
    try:
        model.setParam(name, value)
        applied_params[name] = value
    except Exception:
        # Некоторые параметры могут отсутствовать в конкретной сборке SCIP.
        pass


def _build_speed_tuning_params(config: Config) -> Dict[str, object]:
    threads = max(1, int(getattr(config, "num_search_workers", 1)))
    return {
        "display/verblevel": 0,
        "parallel/maxnthreads": threads,
        "lp/threads": threads,
        "presolving/maxrounds": 2,
        "presolving/maxrestarts": 0,
        "separating/maxrounds": 2,
        "separating/maxroundsroot": 8,
    }


def scip_solver(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config: Config = None,
        time_limit_seconds: int = 60,
        use_neighbor_restrictions: bool = True,
        enable_speed_tuning: bool = False,
        custom_scip_params: Optional[Dict[str, object]] = None,
        visualize: bool = True):

    if not SCIP_AVAILABLE:
        raise ImportError(
            "pyscipopt не установлен. Установите pip install pyscipopt и убедитесь, что SCIP доступен в PATH"
        )

    if config is None:
        config = Config(data_path="data/")

    timing = {}
    
    # Время создания модели
    model_start = time.time()
    
    # Создание модели
    model = Model("stand_assignment")
    applied_scip_params: Dict[str, object] = {}
    _set_scip_param_safe(model, "limits/time", float(time_limit_seconds), applied_scip_params)
    if enable_speed_tuning:
        tuning_params = _build_speed_tuning_params(config)
        if custom_scip_params:
            tuning_params.update(custom_scip_params)
        for param_name, param_value in tuning_params.items():
            _set_scip_param_safe(model, param_name, param_value, applied_scip_params)
        if applied_scip_params:
            print("\nSCIP speed-tuning параметры:")
            for param_name, param_value in applied_scip_params.items():
                if param_name != "limits/time":
                    print(f"  {param_name} = {param_value}")
    
    timing['model_creation'] = time.time() - model_start

    num_flights = len(flights)
    num_parking_spots = len(stands)
    max_tugs = config.max_tugs
    tug_duration = timedelta(minutes=config.tug_duration)
    time_horizon = timedelta(days=config.time_horizon)
    time_step = timedelta(minutes=config.time_step)
    num_time_steps = int(time_horizon / time_step)
    start_time = datetime.strptime(config.start_date, "%Y-%m-%d %H:%M:%S")
    time_grid = [start_time + i * time_step for i in range(num_time_steps)]
    arrival_times = [flight.start_time for flight in flights]
    departure_times = [flight.end_time for flight in flights]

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

    # Предпроверка infeasible: у рейсов нет ни одной допустимой стоянки.
    prohibited_assignments_set = set(prohibited_assignments_data)
    prohibited_assignments = [
        (i, j)
        for i, flight in enumerate(flights)
        for j, stand in enumerate(stands)
        if (stand.AC_stand_code, flight.AC_Synchron_code) in prohibited_assignments_set
    ]
    prohibited_count_by_flight = [0] * num_flights
    for f_idx, _ in prohibited_assignments:
        prohibited_count_by_flight[f_idx] += 1
    infeasible_flights = [
        f_idx for f_idx in range(num_flights)
        if prohibited_count_by_flight[f_idx] >= num_parking_spots
    ]
    if infeasible_flights:
        timing['total'] = time.time() - model_start
        return {
            'status': 'infeasible',
            'objective_value': None,
            'timing': timing,
            'applied_scip_params': applied_scip_params
        }

    # Время создания переменных
    vars_start = time.time()

    # Создание переменных (как в cp_sat_base_vg: полная сетка f-s-t)
    x = {}
    y = {}
    for f in range(num_flights):
        for s in range(num_parking_spots):
            for t in range(num_time_steps):
                x[(f, s, t)] = model.addVar(vtype="B", name=f"x_{f}_{s}_{t}")
                y[(f, s, t)] = model.addVar(vtype="B", name=f"y_{f}_{s}_{t}")
    
    timing['variables_creation'] = time.time() - vars_start

    # Время добавления ограничений
    constraints_start = time.time()

    # Быстрая проверка емкости по времени.
    active_flights_per_t = [
        sum(1 for f in range(num_flights) if arrival_times[f] <= time_grid[t] <= departure_times[f])
        for t in range(num_time_steps)
    ]
    peak_active_flights = max(active_flights_per_t) if active_flights_per_t else 0
    if peak_active_flights > num_parking_spots:
        timing['constraints_creation'] = time.time() - constraints_start
        timing['total'] = time.time() - model_start
        return {
            'status': 'infeasible',
            'objective_value': None,
            'timing': timing,
            'applied_scip_params': applied_scip_params
        }

    # Ограничения по времени для рейсов.
    for f in range(num_flights):
        start_idx = bisect_left(time_grid, arrival_times[f])
        end_idx = bisect_right(time_grid, departure_times[f]) - 1
        start_idx = max(0, min(start_idx, num_time_steps))
        end_idx = max(-1, min(end_idx, num_time_steps - 1))

        for t in range(0, start_idx):
            for s in range(num_parking_spots):
                model.addCons(x[(f, s, t)] == 0)

        if start_idx <= end_idx:
            for t in range(start_idx, end_idx + 1):
                model.addCons(quicksum(x[(f, s, t)] for s in range(num_parking_spots)) == 1)

        for t in range(end_idx + 1, num_time_steps):
            for s in range(num_parking_spots):
                model.addCons(x[(f, s, t)] == 0)

    # Ограничения на использование стоянок.
    for s in range(num_parking_spots):
        for t in range(num_time_steps):
            model.addCons(quicksum(x[(f, s, t)] for f in range(num_flights)) <= 1)

    # Запрещенные назначения.
    for f, s in prohibited_assignments:
        for t in range(num_time_steps):
            model.addCons(x[(f, s, t)] == 0)

    # Ограничения по соседству.
    neighbor_restrictions_set = set(neighbor_restrictions_data)
    restricted_stand_pairs = [
        (j, l)
        for j, stand1 in enumerate(stands)
        for l, stand2 in enumerate(stands)
        if (stand1.AC_stand_code, stand2.AC_stand_code) in neighbor_restrictions_set
    ]
    if getattr(config, "use_neighbor_restrictions", True):
        for s1, s2 in restricted_stand_pairs:
            for f1 in range(num_flights):
                for f2 in range(f1 + 1, num_flights):
                    for t in range(num_time_steps):
                        model.addCons(x[(f1, s1, t)] + x[(f2, s2, t)] <= 1)

    # Ограничения буксиров.
    use_tug_constraints = getattr(config, "use_tug_constraints", True)
    active_arrivals_by_t = [[] for _ in range(num_time_steps)]
    for f in range(num_flights):
        tug_start_idx = bisect_left(time_grid, arrival_times[f])
        tug_end_idx_exclusive = bisect_left(time_grid, arrival_times[f] + tug_duration)
        tug_start_idx = max(0, min(tug_start_idx, num_time_steps))
        tug_end_idx_exclusive = max(0, min(tug_end_idx_exclusive, num_time_steps))
        for t in range(tug_start_idx, tug_end_idx_exclusive):
            active_arrivals_by_t[t].append(f)

    if use_tug_constraints:
        for t in range(num_time_steps):
            active_tug_count = [
                y[(f, s, t)]
                for f in active_arrivals_by_t[t]
                for s in range(num_parking_spots)
            ]
            if active_tug_count:
                model.addCons(quicksum(active_tug_count) <= max_tugs)

        # Эквивалент AddBoolXOr([x_t-1, x_t, y_t-1, True]) -> y_t-1 == x_t-1 XOR x_t.
        for f in range(num_flights):
            for s in range(num_parking_spots):
                arr_tow = getattr(stands[s], "arr_tow", None)
                dep_tow = getattr(stands[s], "dep_tow", None)
                for t in range(1, num_time_steps):
                    cond_arr = (
                        arr_tow == 'N' and
                        time_grid[t - 1] <= arrival_times[f] and
                        time_grid[t] >= arrival_times[f]
                    )
                    cond_dep = (
                        dep_tow == 'N' and
                        time_grid[t - 1] <= departure_times[f] and
                        time_grid[t] >= departure_times[f]
                    )
                    cond_inside = (
                        time_grid[t - 1] >= arrival_times[f] and
                        time_grid[t] >= arrival_times[f] and
                        time_grid[t - 1] <= departure_times[f] and
                        time_grid[t] <= departure_times[f]
                    )
                    if cond_arr or cond_dep or cond_inside:
                        prev_x = x[(f, s, t - 1)]
                        cur_x = x[(f, s, t)]
                        prev_y = y[(f, s, t - 1)]
                        model.addCons(prev_y >= prev_x - cur_x)
                        model.addCons(prev_y >= cur_x - prev_x)
                        model.addCons(prev_y <= prev_x + cur_x)
                        model.addCons(prev_y <= 2 - prev_x - cur_x)
    else:
        for f in range(num_flights):
            for s in range(num_parking_spots):
                for t in range(num_time_steps):
                    model.addCons(y[(f, s, t)] == 0)
    
    timing['constraints_creation'] = time.time() - constraints_start

    # Целевая функция как в cp_sat_base_vg.
    objective_scale = 10.0
    tug_penalty_units = 1.0
    obj_terms = []
    for f in range(num_flights):
        for s in range(num_parking_spots):
            sat = float(satisfaction[f][s])
            penalty = float(group_type_penalties[f][s])
            for t in range(num_time_steps):
                obj_terms.append(objective_scale * sat * x[(f, s, t)])
                obj_terms.append(objective_scale * penalty * x[(f, s, t)])
                obj_terms.append(-tug_penalty_units * y[(f, s, t)])
    model.setObjective(quicksum(obj_terms), sense="maximize")

    # Время решения
    solve_start = time.time()
    
    # Оптимизация
    model.optimize()
    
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
    if visualize:
        visualize_scip_results(flights, stands, x, y, time_grid, config, kk, model)

    status = model.getStatus()
    objective = None
    try:
        objective = model.getObjVal()
    except Exception:
        objective = None

    return {
        'status': status,
        'objective_value': objective,
        'timing': timing,
        'applied_scip_params': applied_scip_params
    }


def scip_solver_tuned(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config: Config = None,
        time_limit_seconds: int = 60,
        custom_scip_params: Optional[Dict[str, object]] = None,
        visualize: bool = True):
    return scip_solver(
        kk=kk,
        flights=flights,
        stands=stands,
        priorities=priorities,
        prohibited_assignments_data=prohibited_assignments_data,
        neighbor_restrictions_data=neighbor_restrictions_data,
        airline_groups=airline_groups,
        config=config,
        time_limit_seconds=time_limit_seconds,
        use_neighbor_restrictions=True,
        enable_speed_tuning=True,
        custom_scip_params=custom_scip_params,
        visualize=visualize
    )


def visualize_scip_results(flights, stands, x, y, time_grid, config, kk, model):
    if model.getStatus() not in ('optimal', 'bestsollimited', 'bestsollenforced'):
        print("Решение ещё не найдено, визуализация невозможна")
        return

    num_parking_spots = len(stands)
    schedule = {spot: [] for spot in range(num_parking_spots)}

    for key in x:
        try:
            val = model.getVal(x[key])
        except Exception:
            val = 0
        if val > 0.5:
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
    ax.set_title("SCIP Flight Schedule")
    ax.grid(True, axis="x", linestyle="--", alpha=config.plot.grid_alpha)
    plt.show()
