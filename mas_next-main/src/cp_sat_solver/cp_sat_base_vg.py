from .loading import *
from .additional_func import *
import os
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from ortools.sat.python import cp_model
from src.config import Config
import time
from typing import Dict, Optional


def _resolve_search_branching(mode):
    mapping = {
        "AUTOMATIC": getattr(cp_model, "AUTOMATIC_SEARCH", 0),
        "FIXED": getattr(cp_model, "FIXED_SEARCH", 1),
        "PORTFOLIO": getattr(cp_model, "PORTFOLIO_SEARCH", 2),
        "LP": getattr(cp_model, "LP_SEARCH", getattr(cp_model, "PORTFOLIO_SEARCH", 2)),
    }
    if isinstance(mode, int):
        return mode
    return mapping.get(str(mode).upper(), mapping["PORTFOLIO"])


def _set_solver_param(params, name, value, applied_params: Optional[Dict[str, object]] = None):
    if value is None:
        return
    if hasattr(params, name):
        setattr(params, name, value)
        if applied_params is not None:
            applied_params[name] = value


def _build_cp_sat_tuning_params(config: Config) -> Dict[str, object]:
    profile = str(getattr(config, "cp_sat_tuned_profile", "aggressive")).lower()
    cpu_workers = max(1, int(os.cpu_count() or 1))
    workers = max(1, max(int(config.num_search_workers), min(cpu_workers, 16)))

    if profile == "balanced":
        params: Dict[str, object] = {
            "num_search_workers": workers,
            "random_seed": int(config.random_seed),
            "relative_gap_limit": float(max(config.relative_gap_limit, 0.03)),
            "absolute_gap_limit": float(max(config.absolute_gap_limit, 1.0)),
            "cp_model_presolve": True,
            "cp_model_probing_level": max(1, int(config.cp_model_probing_level)),
            "linearization_level": max(1, int(config.linearization_level)),
            "search_branching": _resolve_search_branching("PORTFOLIO"),
            "use_lns": True,
            "use_feasibility_pump": True,
            "log_search_progress": bool(config.log_search_progress),
        }
        if float(config.max_deterministic_time) > 0:
            params["max_deterministic_time"] = float(config.max_deterministic_time)
        return params

    tuned_det_time = float(getattr(config, "cp_sat_tuned_max_deterministic_time", 0.0))
    params = {
        "num_search_workers": workers,
        "random_seed": int(config.random_seed),
        "relative_gap_limit": float(max(config.relative_gap_limit, float(getattr(config, "cp_sat_tuned_relative_gap", 0.03)))),
        "absolute_gap_limit": float(max(config.absolute_gap_limit, float(getattr(config, "cp_sat_tuned_absolute_gap", 2.0)))),
        "cp_model_presolve": True,
        "cp_model_probing_level": 0,
        "linearization_level": 0,
        "search_branching": _resolve_search_branching("PORTFOLIO"),
        "use_lns": True,
        "use_feasibility_pump": True,
        "stop_after_first_solution": bool(getattr(config, "cp_sat_tuned_stop_after_first_solution", False)),
        "log_search_progress": bool(config.log_search_progress),
    }
    if tuned_det_time > 0:
        params["max_deterministic_time"] = tuned_det_time
    tuned_conflicts = int(getattr(config, "cp_sat_tuned_max_conflicts", 0) or 0)
    if tuned_conflicts > 0:
        params["max_number_of_conflicts"] = tuned_conflicts
    return params


def cp_sat_solver(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config: Config = None,
        enable_speed_tuning: bool = False,
        custom_cp_sat_params: Optional[Dict[str, object]] = None,
        visualize: bool = True):

    timing = {}

    # Проверка входных данных
    print("\nВходные данные:")
    print(f"Количество рейсов: {len(flights)}")
    print(f"Количество стоянок: {len(stands)}")
    print(f"Количество приоритетов: {len(priorities)}")
    print(f"Количество запрещенных назначений: {len(prohibited_assignments_data)}")
    print(f"Количество ограничений по соседству: {len(neighbor_restrictions_data)}")

    # Используем значения из конфига, если он предоставлен
    if config is None:
        config = Config(data_path="data/")

    # Время создания модели
    model_start = time.time()

    model = cp_model.CpModel()
    num_flights = len(flights)
    num_parking_spots = len(stands)

    timing['model_creation'] = time.time() - model_start

    # Используем параметры из конфига
    max_tugs = config.max_tugs
    tug_duration = timedelta(minutes=config.tug_duration)
    time_horizon = timedelta(days=config.time_horizon)
    time_step = timedelta(minutes=config.time_step)

    num_time_steps = int(time_horizon / time_step)

    # Используем дату начала из конфига
    start_time = datetime.strptime(config.start_date, "%Y-%m-%d %H:%M:%S")
    time_grid = [start_time + i * time_step for i in range(num_time_steps)]

    # Вывод временных параметров
    print("\nВременные параметры:")
    print(f"Временной горизонт: {time_horizon}")
    print(f"Временной шаг: {time_step}")
    print(f"Количество временных шагов: {num_time_steps}")
    print(f"Начальное время: {start_time}")

    # Время добавления переменных
    vars_start = time.time()

    arrival_times = [flight.start_time for flight in flights]
    departure_times = [flight.end_time for flight in flights]

    print(f"Время прибытия первого рейса: {min(arrival_times)}")
    print(f"Время отправления последнего рейса: {max(departure_times)}")

    satisfaction = [[fit(flight, stand, priorities)
                     for stand in stands] for flight in flights]

    print("\nМатрица удовлетворенности:")
    print(f"Размерность: {len(satisfaction)}x{len(satisfaction[0]) if satisfaction else 0}")
    print(f"Мин. удовлетворенность: {min(min(row) for row in satisfaction) if satisfaction else 'N/A'}")
    print(f"Макс. удовлетворенность: {max(max(row) for row in satisfaction) if satisfaction else 'N/A'}")

    prohibited_assignments = [
        (i, j) for i, flight in enumerate(flights)
        for j, stand in enumerate(stands)
        if (stand.AC_stand_code, flight.AC_Synchron_code) in prohibited_assignments_data
    ]

    neighbor_restrictions = [(i, j, k, l)
        for i, flight1 in enumerate(flights)
        for k, flight2 in enumerate(flights) if i != k
        for j, stand1 in enumerate(stands)
        for l, stand2 in enumerate(stands)
        if (stand1.AC_stand_code, stand2.AC_stand_code) in neighbor_restrictions_data
    ]

    # Создание переменных решения
    print("\nСоздание переменных модели...")
    assignment = [[[model.NewBoolVar(f'flight_{flight}_spot_{spot}_time_{t}')
                   for t in range(num_time_steps)]
                   for spot in range(num_parking_spots)]
                   for flight in range(num_flights)]

    tug_usage = [[[model.NewBoolVar(f'tug_flight_{flight}_spot_{spot}_time_{t}')
                   for t in range(num_time_steps)]
                   for spot in range(num_parking_spots)]
                   for flight in range(num_flights)]

    timing['variables_creation'] = time.time() - vars_start

    print("Добавление ограничений...")
    # Время добавления ограничений
    constraints_start = time.time()

    # Ограничения по времени для рейсов
    for flight in range(num_flights):
        for t in range(num_time_steps):
            if time_grid[t] < arrival_times[flight] or time_grid[t] > departure_times[flight]:
                for spot in range(num_parking_spots):
                    model.Add(assignment[flight][spot][t] == 0)
            else:
                model.Add(sum(assignment[flight][spot][t]
                          for spot in range(num_parking_spots)) == 1)

    # Ограничения на использование стоянок
    for spot in range(num_parking_spots):
        for t in range(num_time_steps):
            model.Add(sum(assignment[flight][spot][t]
                      for flight in range(num_flights)) <= 1)

    # Запрещенные назначения
    for flight, spot in prohibited_assignments:
        for t in range(num_time_steps):
            model.Add(assignment[flight][spot][t] == 0)

    # Ограничения по соседству
    for flight1, spot1, flight2, spot2 in neighbor_restrictions:
        for t in range(num_time_steps):
            model.AddBoolOr([assignment[flight1][spot1][t].Not(),
                            assignment[flight2][spot2][t].Not()])

    # Ограничения на использование буксиров (общее количество)
    for t in range(num_time_steps):
        active_tug_count = []
        for flight in range(num_flights):
            for spot in range(num_parking_spots):
                if arrival_times[flight] <= time_grid[t] < arrival_times[flight] + tug_duration:
                    active_tug_count.append(tug_usage[flight][spot][t])
        if active_tug_count:
            model.Add(sum(active_tug_count) <= max_tugs)

    # Ограничения на использование буксиров при смене стоянок
    for flight in range(num_flights):
        for spot in range(num_parking_spots):
            for t in range(1, num_time_steps):
                if (stands[spot].arr_tow == 'N') and (
                        time_grid[t - 1] <= arrival_times[flight]) and (time_grid[t] >= arrival_times[flight]):
                    model.AddBoolXOr([assignment[flight][spot][t - 1],
                                      assignment[flight][spot][t],
                                      tug_usage[flight][spot][t - 1],
                                      True])
                elif (stands[spot].dep_tow == 'N') and (time_grid[t - 1] <= departure_times[flight]) and (time_grid[t] >= departure_times[flight]):
                    model.AddBoolXOr([assignment[flight][spot][t - 1],
                                      assignment[flight][spot][t],
                                      tug_usage[flight][spot][t - 1],
                                      True])
                elif (time_grid[t - 1] >= arrival_times[flight]) and (time_grid[t] >= arrival_times[flight]) and (time_grid[t - 1] <= departure_times[flight]) and (time_grid[t] <= departure_times[flight]):
                    model.AddBoolXOr([assignment[flight][spot][t - 1],
                                      assignment[flight][spot][t],
                                      tug_usage[flight][spot][t - 1],
                                      True])

    # Создаем матрицу штрафов для несоответствия групп и типов стоянок
    group_type_penalties = []
    for flight in range(num_flights):
        penalties_row = []
        for spot in range(num_parking_spots):
            penalty = 0
            # Получаем группу авиакомпании для текущего рейса
            airline_group = next(
                (g for g in airline_groups if g.airline_group_name == flights[flight].airline),
                None
            )

            if airline_group:
                # Проверяем соответствие типа стоянки группе авиакомпании
                if airline_group.airline_group_name == "lowcosters" and stands[spot].AC_type_name != "МС с телетрапом":
                    penalty = -5  # Штраф за неправильный тип стоянки для lowcosters
                elif airline_group.airline_group_name == "cargo" and stands[spot].AC_type_name != "Технические МС":
                    penalty = -5  # Штраф за неправильный тип стоянки для cargo

            penalties_row.append(penalty)
        group_type_penalties.append(penalties_row)

    # Целевая функция
    model.Maximize(sum(
        satisfaction[flight][spot] * assignment[flight][spot][t] -    # удовлетворенность
        0.1 * tug_usage[flight][spot][t] +                           # штраф за буксиры
        group_type_penalties[flight][spot] * assignment[flight][spot][t]  # штраф за несоответствие групп
        for flight in range(num_flights)
        for spot in range(num_parking_spots)
        for t in range(num_time_steps)
    ))

    timing['constraints_creation'] = time.time() - constraints_start

    # Решение модели
    print("\nЗапуск решателя...")
    solver = cp_model.CpSolver()
    params = solver.parameters

    # Настройка параметров решателя (опционально)
    solver.parameters.max_time_in_seconds = config.time_limit if hasattr(config, 'time_limit') else 300
    if hasattr(config, 'num_search_workers'):
        solver.parameters.num_search_workers = config.num_search_workers

    # Совместимость с вызовами tuned: применяем переданные custom параметры только к решателю.
    applied_cp_sat_params: Dict[str, object] = {
        'max_time_in_seconds': solver.parameters.max_time_in_seconds,
        'num_search_workers': solver.parameters.num_search_workers,
    }
    if enable_speed_tuning:
        tuning_params = _build_cp_sat_tuning_params(config)
        if custom_cp_sat_params:
            tuning_params.update(custom_cp_sat_params)
        for param_name, param_value in tuning_params.items():
            _set_solver_param(params, param_name, param_value, applied_cp_sat_params)
        print("\nCP-SAT tuned параметры:")
        for param_name, param_value in applied_cp_sat_params.items():
            if param_name != "max_time_in_seconds":
                print(f"  {param_name} = {param_value}")
    elif custom_cp_sat_params:
        for param_name, param_value in custom_cp_sat_params.items():
            _set_solver_param(params, param_name, param_value, applied_cp_sat_params)

    # Время решения
    solve_start = time.time()
    status = solver.Solve(model)
    timing['solving'] = time.time() - solve_start

    # Общее время
    timing['total'] = time.time() - model_start

    # Вывод статистики по времени
    print("\nСтатистика по времени:")
    print(f"Создание модели: {timing['model_creation']:.2f} сек")
    print(f"Создание переменных: {timing['variables_creation']:.2f} сек")
    print(f"Создание ограничений: {timing['constraints_creation']:.2f} сек")
    print(f"Решение: {timing['solving']:.2f} сек")
    print(f"Общее время: {timing['total']:.2f} сек")

    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        if visualize:
            print('\nПодробный анализ решения:')
            total_penalty = 0
            total_satisfaction = 0
            total_tug_usage = 0

            schedule = {spot: [] for spot in range(num_parking_spots)}
            tugs = []
            tugs_t = []

            for t in range(num_time_steps):
                cur_tg = 0
                for flight in range(num_flights):
                    for spot in range(num_parking_spots):
                        if solver.BooleanValue(assignment[flight][spot][t]):
                            schedule[spot].append((time_grid[t], flight))

                            penalty = group_type_penalties[flight][spot]
                            sat = satisfaction[flight][spot]
                            tug = solver.BooleanValue(tug_usage[flight][spot][t])

                            total_penalty += penalty
                            total_satisfaction += sat
                            total_tug_usage += tug

                        if solver.BooleanValue(tug_usage[flight][spot][t]):
                            cur_tg = cur_tg + 1

                if (time_grid[t] >= arrival_times[0]) and (time_grid[t] <= max(departure_times)):
                    tugs.append(cur_tg)
                    tugs_t.append(
                        (start_time - arrival_times[0] + t * time_step).total_seconds() / 3600)

            print("\nИтоговая статистика:")
            print(f"Общий штраф за несоответствие групп: {total_penalty}")
            print(f"Общая удовлетворенность: {total_satisfaction}")
            print(f"Общее использование буксиров: {total_tug_usage}")
            print(f"Итоговое значение целевой функции: {solver.ObjectiveValue()}")

            # Визуализация
            print("\nПодготовка визуализации...")
            colormap = plt.cm.get_cmap(config.plot.colormap, kk)
            fig, ax = plt.subplots(
                figsize=(
                    config.plot.figure_size.width,
                    config.plot.figure_size.height
                )
            )

            color_map = {}
            handles = []

            for spot, flights_list in schedule.items():
                if flights_list:
                    print(f"Стоянка {spot}: {len(flights_list)} назначений")
                flights_list = sorted(flights_list, key=lambda x: x[0])
                for i in range(1, len(flights_list) + 1):
                    start_time, flight_id = flights_list[i - 1]
                    end_time = start_time + time_step
                    color = colormap(flight_id % kk)

                    bar = ax.barh(
                        spot,
                        (end_time - start_time).total_seconds() / 3600,
                        left=(start_time - arrival_times[0]).total_seconds() / 3600,
                        color=color,
                        edgecolor="black",
                    )

                    bar_width = (end_time - start_time).total_seconds() / 3600
                    bar_left = (start_time - arrival_times[0]).total_seconds() / 3600
                    center_x = bar_left + bar_width/2

                    fontsize = min(8, bar_width * 40)

                    ac_type = stands[spot].AC_type_name
                    if len(ac_type) > 8:
                        ac_type = ac_type[:7] + '.'

                    text = ax.text(
                        center_x,
                        spot,
                        f"{flight_id}\n{ac_type}",
                        ha='center',
                        va='center',
                        color='black',
                        fontsize=fontsize,
                        fontweight='normal'
                    )

                    renderer = plt.gcf().canvas.get_renderer()
                    bbox = text.get_window_extent(renderer=renderer)
                    bar_bbox = bar[0].get_window_extent(renderer=renderer)

                    if bbox.width > bar_bbox.width or bbox.height > bar_bbox.height:
                        new_fontsize = fontsize * min(bar_bbox.width/bbox.width, bar_bbox.height/bbox.height) * 0.9
                        text.set_fontsize(new_fontsize)

            ax.set_xlabel("Time (Hours from Start)", fontsize=12)
            ax.set_ylabel("Parking Spots", fontsize=12)
            ax.set_title("Flight Schedule Visualization", fontsize=14)
            ax.grid(True, axis="x", linestyle="--", alpha=config.plot.grid_alpha)
            ax.legend(
                handles,
                [handle.get_label() for handle in handles],
                loc="upper right",
                title="Flights"
            )

            ax2 = ax.twinx()
            ax2.set_ylabel('Tug usage cnt')
            ax2.plot(tugs_t, tugs, color='black')

            print("\nОтображение графика...")
            plt.show()
        else:
            print("Визуализация отключена (visualize=false).")
    else:
        print('No solution found.')

    result = {
        'status': status,
        'objective_value': solver.ObjectiveValue() if status in [cp_model.OPTIMAL, cp_model.FEASIBLE] else None,
        'timing': timing,
        'applied_cp_sat_params': applied_cp_sat_params
    }

    return result


def cp_sat_solver_tuned(
        kk,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config: Config = None,
        custom_cp_sat_params: Optional[Dict[str, object]] = None,
        visualize: bool = True):
    return cp_sat_solver(
        kk=kk,
        flights=flights,
        stands=stands,
        priorities=priorities,
        prohibited_assignments_data=prohibited_assignments_data,
        neighbor_restrictions_data=neighbor_restrictions_data,
        airline_groups=airline_groups,
        config=config,
        enable_speed_tuning=True,
        custom_cp_sat_params=custom_cp_sat_params,
        visualize=visualize
    )
