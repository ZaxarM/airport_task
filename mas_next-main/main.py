import click
import sys
import os
import yaml

os.environ["XDG_CACHE_HOME"] = "/tmp"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

from pathlib import Path
from src.config import Config


def _domain_api():
    from src.object.loading import (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
    )
    from src.object.dataclass import InputData
    return (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
        InputData,
    )


def _load_restrictions(static_rules_path, stands, flights):
    from src.cp_sat_solver.loading import (
        load_prohibited_assignments,
        load_neighbor_restrictions,
    )
    prohibited_assignments_data = load_prohibited_assignments(
        static_rules_path,
        stands,
        flights,
    )
    neighbor_restrictions_data = load_neighbor_restrictions(
        static_rules_path,
        flights,
    )
    return prohibited_assignments_data, neighbor_restrictions_data


def load_config(config_path: str) -> Config:
    """Загрузка конфигурации из YAML файла"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
            print("\nЗагруженная конфигурация:")
            print(yaml.dump(config_dict, default_flow_style=False))
        return Config.from_dict(config_dict)
    except Exception as e:
        click.echo(f"Ошибка при загрузке конфигурации: {str(e)}", err=True)
        sys.exit(1)

def example_Agent(config: Config):
    """Решение задачи с использованием агентного подхода"""
    import matplotlib.pyplot as plt
    from src.agent.creating_agents import create_agents
    from src.environment.parallel_env import Environment_par
    from src.environment.sequential_env import Environment_seq

    (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
        InputData,
    ) = _domain_api()

    print("\nЗапуск агентного метода...")
    
    print("Загрузка данных...")
    priorities = load_stand_priorities(config.dynamic_rules_path)
    print(f"Загружено приоритетов: {len(priorities)}")
    
    input_data = InputData(
        flights=load_flight_data(config.flights_path),
        airline_groups=load_airline_groups(config.dynamic_rules_path),
        stands=load_stand_data(config.dynamic_rules_path),
        stand_tows=load_stand_tows(config.static_rules_path),
    )
    
    print(f"Загружено рейсов: {len(input_data.flights)}")
    print(f"Загружено стоянок: {len(input_data.stands)}")
    print(f"Загружено групп авиакомпаний: {len(input_data.airline_groups)}")
    print(f"Загружено данных о буксировке: {len(input_data.stand_tows)}")
    
    print("\nСоздание агентов...")
    agents_ac, agents_stand = create_agents(input_data, config.solver_cnt_vs, priorities)
    print(f"Создано агентов ВС: {len(agents_ac)}")
    print(f"Создано агентов стоянок: {len(agents_stand)}")
    
    if config.is_parallel:
        print("\nЗапуск параллельной оптимизации...")
        env = Environment_par(agents_ac, agents_stand)
    else:
        print("\nЗапуск последовательной оптимизации...")
        env = Environment_seq(agents_ac, agents_stand)
    
    for a in agents_ac:
        a.env = env
    for a in agents_stand:
        a.env = env
    
    print("\nЗапуск процесса оптимизации...")
    env.optimization()
    
    print('\nРезультаты оптимизации:')
    print('RESULT AIRCRAFT (первые 10):')
    for i in range(min(10, len(agents_ac))):
        print(f"Aircraft {agents_ac[i].id}: coalition={agents_ac[i].coalition_id}, schedule={agents_ac[i].schedule}")
    
    print('\nRESULT STAND (первые 10):')
    for i in range(min(10, len(agents_stand))):
        print(f"Stand {agents_stand[i].id}: coalition={agents_stand[i].coalition_id}, schedule={agents_stand[i].schedule}")
    
    print('\nRESULT FIT (sum, min) from iterations:')
    print(env.fittnes)
    
    print("\nПодготовка визуализации...")
    sum_fit = [pair[0] for pair in env.fittnes]
    min_fit = [pair[1] for pair in env.fittnes]
    
    plt.figure(figsize=(
        config.plot.figure_size.width,
        config.plot.figure_size.height
    ))
    plt.plot(sum_fit, label='sum fit')
    plt.plot(min_fit, label='min fit')
    plt.legend()
    plt.grid(True, alpha=config.plot.grid_alpha)
    plt.title("Optimization Progress")
    plt.xlabel("Iteration")
    plt.ylabel("Fitness Value")
    
    print("Отображение графика...")
    plt.show()
    
    print("\nСоздание бар-графика расписания стоянок...")
    
    fig, ax = plt.subplots(figsize=(config.plot.figure_size.width, config.plot.figure_size.height))
    
    colormap = plt.cm.get_cmap(config.plot.colormap, 30)
    # Определяем общую левую границу
    global_start_time = min(
        min(stand_agent.schedule, key=lambda x: x[0])[0] 
        for stand_agent in agents_stand if stand_agent.schedule
    )
    
    for stand_agent in agents_stand:
        schedule = stand_agent.schedule
        spot = stand_agent.id
        
        if schedule:
            flights_list = sorted(schedule, key=lambda x: x[0])
            for i, (start_time, end_time) in enumerate(flights_list):
                flight_id = schedule[(start_time,end_time)].id
                color = colormap(flight_id%30)
                
                bar = ax.barh(
                    spot,
                    (end_time - start_time).total_seconds() / 3600,
                    left=(start_time - global_start_time).total_seconds() / 3600,
                    color=color,
                    edgecolor="black",
                )
                
                bar_width = (end_time - start_time).total_seconds() / 3600
                bar_left = (start_time - global_start_time).total_seconds() / 3600
                center_x = bar_left + bar_width / 2
                fontsize = min(8, bar_width * 40)
                
                text = ax.text(
                    center_x,
                    spot,
                    f"{flight_id}",
                    ha='center',
                    va='center',
                    color='black',
                    fontsize=fontsize,
                    fontweight='normal'
                )
                
    ax.set_xlabel("Time (Hours from Start)", fontsize=12)
    ax.set_ylabel("Parking Spots", fontsize=12)
    ax.set_title("Flight Schedule Visualization", fontsize=14)
    ax.grid(True, axis="x", linestyle="--", alpha=config.plot.grid_alpha)
    
    print("\nОтображение графика...")
    plt.show()

def example_cp_sat(config: Config):
    """Решение задачи с использованием CP-SAT solver (baseline без speed-tuning параметров)"""
    from src.cp_sat_solver.cp_sat_base_vg import cp_sat_solver

    print("\nЗапуск CP-SAT baseline метода...")
    data = _load_cp_sat_problem_data(config)

    print("\nЗапуск CP-SAT baseline solver...")
    result = cp_sat_solver(
        config.solver_cnt_vs,
        data["flights"],
        data["stands"],
        data["priorities"],
        data["prohibited_assignments_data"],
        data["neighbor_restrictions_data"],
        data["airline_groups"],
        config=config,
        enable_speed_tuning=False
    )
    print(f"Статус решения: {result['status']}")
    print(f"Значение целевой функции: {result['objective_value']}")


def _load_cp_sat_problem_data(config: Config):
    (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
        InputData,
    ) = _domain_api()

    print("Загрузка данных...")
    priorities = load_stand_priorities(config.dynamic_rules_path)
    print(f"Загружено приоритетов: {len(priorities)}")

    input_data = InputData(
        flights=load_flight_data(config.flights_path),
        airline_groups=load_airline_groups(config.dynamic_rules_path),
        stands=load_stand_data(config.dynamic_rules_path),
        stand_tows=load_stand_tows(config.static_rules_path),
    )

    print(f"\nПути к данным:")
    print(f"Директория данных: {config.data_path}")
    print(f"Файл рейсов: {config.flights_path}")
    print(f"Динамические правила: {config.dynamic_rules_path}")
    print(f"Статические правила: {config.static_rules_path}")

    print(f"\nСтатистика загруженных данных:")
    print(f"Всего рейсов: {len(input_data.flights)}")
    print(f"Всего стоянок: {len(input_data.stands)}")
    print(f"Всего групп авиакомпаний: {len(input_data.airline_groups)}")
    print(f"Всего данных о буксировке: {len(input_data.stand_tows)}")

    print("\nВыбор подмножества данных для оптимизации...")
    start_index = 100
    step = 50
    flights = input_data.flights[start_index::step][:config.solver_cnt_vs]
    stands = input_data.stands[10:(80)]
    airline_groups = input_data.airline_groups

    print(f"Выбрано рейсов: {len(flights)}")
    print(f"Выбрано стоянок: {len(stands)}")

    print("\nЗагрузка дополнительных ограничений...")
    prohibited_assignments_data, neighbor_restrictions_data = _load_restrictions(
        config.static_rules_path,
        stands,
        flights,
    )

    print(f"Загружено запрещенных назначений: {len(prohibited_assignments_data)}")
    print(f"Загружено ограничений по соседству: {len(neighbor_restrictions_data)}")

    return {
        "priorities": priorities,
        "flights": flights,
        "stands": stands,
        "airline_groups": airline_groups,
        "prohibited_assignments_data": prohibited_assignments_data,
        "neighbor_restrictions_data": neighbor_restrictions_data,
    }


def example_cp_sat_tuned(config: Config):
    """Решение задачи с использованием CP-SAT solver + speed tuning"""
    from src.cp_sat_solver.cp_sat_base_vg import cp_sat_solver_tuned

    print("\nЗапуск CP-SAT tuned метода...")
    data = _load_cp_sat_problem_data(config)

    print("\nЗапуск CP-SAT tuned solver...")
    result = cp_sat_solver_tuned(
        config.solver_cnt_vs,
        data["flights"],
        data["stands"],
        data["priorities"],
        data["prohibited_assignments_data"],
        data["neighbor_restrictions_data"],
        data["airline_groups"],
        config=config
    )
    print(f"Статус решения: {result['status']}")
    print(f"Значение целевой функции: {result['objective_value']}")


def example_cp_sat_compare(config: Config):
    """Сравнение скорости CP-SAT baseline vs tuned на одинаковых данных"""
    from src.cp_sat_solver.cp_sat_base_vg import cp_sat_solver, cp_sat_solver_tuned

    print("\nЗапуск сравнения CP-SAT baseline vs tuned...")
    data = _load_cp_sat_problem_data(config)
    max_quality_loss_pct = float(getattr(config, "cp_sat_tuned_max_quality_loss_pct", 1.5))
    initial_tuned_profile = str(getattr(config, "cp_sat_tuned_profile", "aggressive"))

    def objective_loss_pct(base_obj, cand_obj):
        if base_obj is None or cand_obj is None:
            return None
        base_val = float(base_obj)
        cand_val = float(cand_obj)
        denom = max(1.0, abs(base_val))
        return max(0.0, (base_val - cand_val) / denom * 100.0)

    print("\n[1/2] CP-SAT baseline...")
    baseline_result = cp_sat_solver(
        config.solver_cnt_vs,
        data["flights"],
        data["stands"],
        data["priorities"],
        data["prohibited_assignments_data"],
        data["neighbor_restrictions_data"],
        data["airline_groups"],
        config=config,
        enable_speed_tuning=False,
        visualize=False
    )

    print("\n[2/2] CP-SAT tuned...")
    tuned_result = cp_sat_solver_tuned(
        config.solver_cnt_vs,
        data["flights"],
        data["stands"],
        data["priorities"],
        data["prohibited_assignments_data"],
        data["neighbor_restrictions_data"],
        data["airline_groups"],
        config=config,
        visualize=False
    )

    baseline_obj = baseline_result.get("objective_value")
    tuned_obj = tuned_result.get("objective_value")
    tuned_loss_pct = objective_loss_pct(baseline_obj, tuned_obj)
    baseline_signature = baseline_result.get("model_signature")
    tuned_signature = tuned_result.get("model_signature")

    print("\nПроверка совпадения модели ограничений:")
    print(f"  baseline signature: {baseline_signature}")
    print(f"  tuned signature:    {tuned_signature}")
    if baseline_signature != tuned_signature:
        raise ValueError(
            "Модель ограничений CP-SAT различается между baseline и tuned. "
            "Тюнинг должен менять только параметры решателя."
        )
    print("  Модель ограничений совпадает: ДА")

    # Quality guard: если aggressive профиль даёт слишком большую просадку objective,
    # пробуем balanced и берём более качественный вариант.
    if (
        tuned_loss_pct is not None
        and tuned_loss_pct > max_quality_loss_pct
        and initial_tuned_profile.lower() == "aggressive"
    ):
        print(
            f"\nQuality guard: tuned objective loss {tuned_loss_pct:.2f}% "
            f"> {max_quality_loss_pct:.2f}% — пробуем профиль 'balanced'."
        )
        prev_profile = config.cp_sat_tuned_profile
        try:
            config.cp_sat_tuned_profile = "balanced"
            balanced_result = cp_sat_solver_tuned(
                config.solver_cnt_vs,
                data["flights"],
                data["stands"],
                data["priorities"],
                data["prohibited_assignments_data"],
                data["neighbor_restrictions_data"],
                data["airline_groups"],
                config=config,
                visualize=False
            )
        finally:
            config.cp_sat_tuned_profile = prev_profile

        balanced_obj = balanced_result.get("objective_value")
        balanced_loss_pct = objective_loss_pct(baseline_obj, balanced_obj)
        if balanced_loss_pct is not None:
            print(f"  balanced objective loss: {balanced_loss_pct:.2f}%")

        should_take_balanced = False
        if balanced_loss_pct is not None and balanced_loss_pct <= max_quality_loss_pct:
            if tuned_loss_pct is None or tuned_loss_pct > max_quality_loss_pct:
                should_take_balanced = True
            else:
                tuned_solving_tmp = float(tuned_result.get("timing", {}).get("solving", 0.0) or 0.0)
                balanced_solving_tmp = float(balanced_result.get("timing", {}).get("solving", 0.0) or 0.0)
                if tuned_solving_tmp <= 0 or (
                    balanced_solving_tmp > 0 and balanced_solving_tmp <= tuned_solving_tmp
                ):
                    should_take_balanced = True

        if should_take_balanced:
            tuned_result = balanced_result
            tuned_obj = balanced_obj
            tuned_loss_pct = balanced_loss_pct
            print("  Выбран результат tuned с профилем 'balanced' (quality guard).")

    baseline_total = float(baseline_result.get("timing", {}).get("total", 0.0) or 0.0)
    tuned_total = float(tuned_result.get("timing", {}).get("total", 0.0) or 0.0)
    baseline_solving = float(baseline_result.get("timing", {}).get("solving", 0.0) or 0.0)
    tuned_solving = float(tuned_result.get("timing", {}).get("solving", 0.0) or 0.0)

    print("\nСравнение времени (сек):")
    print(f"  baseline total: {baseline_total:.2f}")
    print(f"  tuned total:    {tuned_total:.2f}")
    if baseline_total > 0 and tuned_total > 0:
        speedup = baseline_total / tuned_total
        print(f"  speedup (baseline/tuned): {speedup:.3f}x")
    print(f"  baseline solving: {baseline_solving:.2f}")
    print(f"  tuned solving:    {tuned_solving:.2f}")
    if baseline_solving > 0 and tuned_solving > 0:
        solve_speedup = baseline_solving / tuned_solving
        print(f"  solving speedup (baseline/tuned): {solve_speedup:.3f}x")
    if tuned_loss_pct is not None:
        print(f"  objective loss vs baseline: {tuned_loss_pct:.2f}% (limit {max_quality_loss_pct:.2f}%)")
    print(f"  tuned profile requested: {initial_tuned_profile}")

    print("\nСравнение статусов и objective:")
    print(f"  baseline status: {baseline_result.get('status')}, objective: {baseline_result.get('objective_value')}")
    print(f"  tuned status:    {tuned_result.get('status')}, objective: {tuned_result.get('objective_value')}")

def example_scip(config: Config):
    """Решение задачи с использованием SCIP solver"""
    from src.scip_solver import scip_solver

    print("\nЗапуск SCIP метода...")
    data = _load_scip_problem_data(config)

    print("\nЗапуск SCIP solver...")
    result = scip_solver(
        config.solver_cnt_vs,
        data["flights"],
        data["stands"],
        data["priorities"],
        data["prohibited_assignments_data"],
        data["neighbor_restrictions_data"],
        data["airline_groups"],
        config=config,
        time_limit_seconds=config.time_limit
    )
    print(f"Статус решения: {result['status']}")
    print(f"Значение целевой функции: {result['objective_value']}")


def _load_scip_problem_data(config: Config):
    (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
        InputData,
    ) = _domain_api()

    print("Загрузка данных...")
    priorities = load_stand_priorities(config.dynamic_rules_path)
    print(f"Загружено приоритетов: {len(priorities)}")

    input_data = InputData(
        flights=load_flight_data(config.flights_path),
        airline_groups=load_airline_groups(config.dynamic_rules_path),
        stands=load_stand_data(config.dynamic_rules_path),
        stand_tows=load_stand_tows(config.static_rules_path),
    )

    print(f"\nСтатистика загруженных данных:")
    print(f"Всего рейсов: {len(input_data.flights)}")
    print(f"Всего стоянок: {len(input_data.stands)}")
    print(f"Всего групп авиакомпаний: {len(input_data.airline_groups)}")
    print(f"Всего данных о буксировке: {len(input_data.stand_tows)}")

    print("\nВыбор подмножества данных для оптимизации...")
    start_index = 100
    step = 50
    flights = input_data.flights[start_index::step][:config.solver_cnt_vs]
    stands = input_data.stands[10:(80)]
    airline_groups = input_data.airline_groups

    print(f"Выбрано рейсов: {len(flights)}")
    print(f"Выбрано стоянок: {len(stands)}")

    print("\nЗагрузка дополнительных ограничений...")
    prohibited_assignments_data, neighbor_restrictions_data = _load_restrictions(
        config.static_rules_path,
        stands,
        flights,
    )

    print(f"Загружено запрещенных назначений: {len(prohibited_assignments_data)}")
    print(f"Загружено ограничений по соседству: {len(neighbor_restrictions_data)}")

    return {
        "priorities": priorities,
        "flights": flights,
        "stands": stands,
        "airline_groups": airline_groups,
        "prohibited_assignments_data": prohibited_assignments_data,
        "neighbor_restrictions_data": neighbor_restrictions_data,
    }


def example_scip_tuned(config: Config):
    """Решение задачи с использованием SCIP solver + speed tuning"""
    from src.scip_solver import scip_solver_tuned

    print("\nЗапуск SCIP tuned метода...")
    data = _load_scip_problem_data(config)

    print("\nЗапуск SCIP tuned solver...")
    result = scip_solver_tuned(
        config.solver_cnt_vs,
        data["flights"],
        data["stands"],
        data["priorities"],
        data["prohibited_assignments_data"],
        data["neighbor_restrictions_data"],
        data["airline_groups"],
        config=config,
        time_limit_seconds=config.time_limit
    )

    print(f"Статус решения: {result['status']}")
    print(f"Значение целевой функции: {result['objective_value']}")


def example_scip_compare(config: Config):
    """Сравнение скорости SCIP baseline vs tuned на одинаковых данных"""
    from src.scip_solver import scip_solver, scip_solver_tuned

    print("\nЗапуск сравнения SCIP baseline vs tuned...")
    data = _load_scip_problem_data(config)

    print("\n[1/2] SCIP baseline...")
    baseline_result = scip_solver(
        config.solver_cnt_vs,
        data["flights"],
        data["stands"],
        data["priorities"],
        data["prohibited_assignments_data"],
        data["neighbor_restrictions_data"],
        data["airline_groups"],
        config=config,
        time_limit_seconds=config.time_limit,
        visualize=False
    )

    print("\n[2/2] SCIP tuned...")
    tuned_result = scip_solver_tuned(
        config.solver_cnt_vs,
        data["flights"],
        data["stands"],
        data["priorities"],
        data["prohibited_assignments_data"],
        data["neighbor_restrictions_data"],
        data["airline_groups"],
        config=config,
        time_limit_seconds=config.time_limit,
        visualize=False
    )

    baseline_total = float(baseline_result.get("timing", {}).get("total", 0.0) or 0.0)
    tuned_total = float(tuned_result.get("timing", {}).get("total", 0.0) or 0.0)

    print("\nСравнение времени (сек):")
    print(f"  baseline total: {baseline_total:.2f}")
    print(f"  tuned total:    {tuned_total:.2f}")
    if baseline_total > 0 and tuned_total > 0:
        speedup = baseline_total / tuned_total
        print(f"  speedup (baseline/tuned): {speedup:.3f}x")

    print("\nСравнение статусов и objective:")
    print(f"  baseline status: {baseline_result.get('status')}, objective: {baseline_result.get('objective_value')}")
    print(f"  tuned status:    {tuned_result.get('status')}, objective: {tuned_result.get('objective_value')}")

def example_cbc(config: Config):
    """Решение задачи с использованием CBC solver"""
    from src.cbc_solver import cbc_solver

    (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
        InputData,
    ) = _domain_api()

    print("\nЗапуск CBC метода...")

    print("Загрузка данных...")
    priorities = load_stand_priorities(config.dynamic_rules_path)
    print(f"Загружено приоритетов: {len(priorities)}")

    input_data = InputData(
        flights=load_flight_data(config.flights_path),
        airline_groups=load_airline_groups(config.dynamic_rules_path),
        stands=load_stand_data(config.dynamic_rules_path),
        stand_tows=load_stand_tows(config.static_rules_path),
    )

    print(f"\nСтатистика загруженных данных:")
    print(f"Всего рейсов: {len(input_data.flights)}")
    print(f"Всего стоянок: {len(input_data.stands)}")
    print(f"Всего групп авиакомпаний: {len(input_data.airline_groups)}")
    print(f"Всего данных о буксировке: {len(input_data.stand_tows)}")

    print("\nВыбор подмножества данных для оптимизации...")
    start_index = 100
    step = 50
    flights = input_data.flights[start_index::step][:config.solver_cnt_vs]
    stands = input_data.stands[10:(30)]
    airline_groups = input_data.airline_groups

    print(f"Выбрано рейсов: {len(flights)}")
    print(f"Выбрано стоянок: {len(stands)}")

    print("\nЗагрузка дополнительных ограничений...")
    prohibited_assignments_data, neighbor_restrictions_data = _load_restrictions(
        config.static_rules_path,
        stands,
        flights,
    )

    print(f"Загружено запрещенных назначений: {len(prohibited_assignments_data)}")
    print(f"Загружено ограничений по соседству: {len(neighbor_restrictions_data)}")

    print("\nЗапуск CBC solver...")
    result = cbc_solver(
        config.solver_cnt_vs,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config=config,
        time_limit_seconds=60
    )

    print(f"Статус решения: {result['status']}")
    print(f"Значение целевой функции: {result['objective_value']}")

    assignment = result.get('assignment', {})
    if assignment:
        print(f"Назначено рейсов: {len(assignment)}")
        print("Примеры назначений:")
        for i, (flight, stand) in enumerate(list(assignment.items())[:5]):
            print(f"  {flight} -> {stand}")
    else:
        print("Назначения не найдены или решение не оптимально")


def example_highs(config: Config):
    """Решение задачи с использованием HiGHS solver"""
    from src.highs_solver import highs_solver

    (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
        InputData,
    ) = _domain_api()

    print("\nЗапуск HiGHS метода...")

    print("Загрузка данных...")
    priorities = load_stand_priorities(config.dynamic_rules_path)
    print(f"Загружено приоритетов: {len(priorities)}")

    input_data = InputData(
        flights=load_flight_data(config.flights_path),
        airline_groups=load_airline_groups(config.dynamic_rules_path),
        stands=load_stand_data(config.dynamic_rules_path),
        stand_tows=load_stand_tows(config.static_rules_path),
    )

    print(f"\nСтатистика загруженных данных:")
    print(f"Всего рейсов: {len(input_data.flights)}")
    print(f"Всего стоянок: {len(input_data.stands)}")
    print(f"Всего групп авиакомпаний: {len(input_data.airline_groups)}")
    print(f"Всего данных о буксировке: {len(input_data.stand_tows)}")

    print("\nВыбор подмножества данных для оптимизации...")
    start_index = 100
    step = 50
    flights = input_data.flights[start_index::step][:config.solver_cnt_vs]
    stands = input_data.stands[10:(80)]
    airline_groups = input_data.airline_groups

    print(f"Выбрано рейсов: {len(flights)}")
    print(f"Выбрано стоянок: {len(stands)}")

    print("\nЗагрузка дополнительных ограничений...")
    prohibited_assignments_data, neighbor_restrictions_data = _load_restrictions(
        config.static_rules_path,
        stands,
        flights,
    )

    print(f"Загружено запрещенных назначений: {len(prohibited_assignments_data)}")
    print(f"Загружено ограничений по соседству: {len(neighbor_restrictions_data)}")

    print("\nЗапуск HiGHS solver...")
    result = highs_solver(
        config.solver_cnt_vs,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config=config,
        time_limit_seconds=60
    )

    print(f"Статус решения: {result['status']}")
    print(f"Значение целевой функции: {result['objective_value']}")
    
    assignment = result['assignment']
    if assignment:
        print(f"Назначено рейсов: {len(assignment)}")
        print("Примеры назначений:")
        for i, (flight, stand) in enumerate(list(assignment.items())[:5]):
            print(f"  {flight} -> {stand}")
    else:
        print("Назначения не найдены или решение не оптимально")

def example_pyomo(config: Config):
    """Решение задачи с использованием PYOMO (relax)"""
    from src.cp_sat_solver.pyomo import pyomo_solver

    (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
        InputData,
    ) = _domain_api()

    print("\nЗапуск relax метода...")
    
    print("Загрузка данных...")
    priorities = load_stand_priorities(config.dynamic_rules_path)
    print(f"Загружено приоритетов: {len(priorities)}")
    
    input_data = InputData(
        flights=load_flight_data(config.flights_path),
        airline_groups=load_airline_groups(config.dynamic_rules_path),
        stands=load_stand_data(config.dynamic_rules_path),
        stand_tows=load_stand_tows(config.static_rules_path),
    )
    

    print(f"\nСтатистика загруженных данных:")
    print(f"Всего рейсов: {len(input_data.flights)}")
    print(f"Всего стоянок: {len(input_data.stands)}")
    print(f"Всего групп авиакомпаний: {len(input_data.airline_groups)}")
    print(f"Всего данных о буксировке: {len(input_data.stand_tows)}")
    
    print("\nВыбор подмножества данных для оптимизации...")
    flights = input_data.flights[10:(10 + config.solver_cnt_vs)]
    stands = input_data.stands[40:(40 + config.solver_cnt_vs)]
    airline_groups = input_data.airline_groups
    for i in range(len(flights)):
        print(flights[i].airline)
    
    print(f"Выбрано рейсов: {len(flights)}")
    print(f"Выбрано стоянок: {len(stands)}")
    
    print("\nЗагрузка дополнительных ограничений...")
    prohibited_assignments_data, neighbor_restrictions_data = _load_restrictions(
        config.static_rules_path,
        stands,
        flights,
    )
    
    print(f"Загружено запрещенных назначений: {len(prohibited_assignments_data)}")
    print(f"Загружено ограничений по соседству: {len(neighbor_restrictions_data)}")
    
    print("\nЗапуск PYOMO solver...")
    pyomo_solver(
        #config.solver_cnt_vs,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config=config
    )
    
def example_cp_sat_intervals(config: Config):
    """Решение задачи с использованием CP-SAT интервального solver"""
    from src.cp_sat_intervals import cp_sat_solver_intervals

    (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
        InputData,
    ) = _domain_api()

    print("\nЗапуск CP-SAT интервального метода...")

    priorities = load_stand_priorities(config.dynamic_rules_path)
    input_data = InputData(
        flights=load_flight_data(config.flights_path),
        airline_groups=load_airline_groups(config.dynamic_rules_path),
        stands=load_stand_data(config.dynamic_rules_path),
        stand_tows=load_stand_tows(config.static_rules_path),
    )

    start_index = 100
    step = 50
    flights = input_data.flights[start_index::step][:config.solver_cnt_vs]
    stands = input_data.stands[10:80]
    airline_groups = input_data.airline_groups

    prohibited_assignments_data, neighbor_restrictions_data = _load_restrictions(
        config.static_rules_path,
        stands,
        flights,
    )

    result = cp_sat_solver_intervals(
        config.solver_cnt_vs,
        flights,
        stands,
        priorities,
        prohibited_assignments_data,
        neighbor_restrictions_data,
        airline_groups,
        config=config
    )

    print(f"\nСтатус решения: {result['status']}")
    print(f"Назначено рейсов: {len(result['assignment'])}")
def example_arhiplex(config: Config):
    """Решение задачи с использованием Arhiplex solver"""
    from src.arhiplex_solver import arhiplex_solver

    (
        load_stand_priorities,
        load_flight_data,
        load_airline_groups,
        load_stand_data,
        load_stand_tows,
        InputData,
    ) = _domain_api()

    print("\n" + "="*60)
    print("ЗАПУСК ARHIPLEX МЕТОДА")
    print("="*60)
    
    print("\nЗагрузка данных...")
    priorities = load_stand_priorities(config.dynamic_rules_path)
    print(f"Загружено приоритетов: {len(priorities)}")

    input_data = InputData(
        flights=load_flight_data(config.flights_path),
        airline_groups=load_airline_groups(config.dynamic_rules_path),
        stands=load_stand_data(config.dynamic_rules_path),
        stand_tows=load_stand_tows(config.static_rules_path),
    )

    print(f"\nСтатистика загруженных данных:")
    print(f"  • Рейсов: {len(input_data.flights)}")
    print(f"  • Стоянок: {len(input_data.stands)}")
    print(f"  • Групп авиакомпаний: {len(input_data.airline_groups)}")
    print(f"  • Данных о буксировке: {len(input_data.stand_tows)}")

    print("\nВыбор подмножества данных для оптимизации...")
    start_index = 100
    step = 50
    flights = input_data.flights[start_index::step][:config.solver_cnt_vs]
    stands = input_data.stands[10:80]  # 70 стоянок
    airline_groups = input_data.airline_groups

    print(f"  • Выбрано рейсов: {len(flights)}")
    print(f"  • Выбрано стоянок: {len(stands)}")

    print("\nЗагрузка дополнительных ограничений...")
    prohibited_assignments_data, neighbor_restrictions_data = _load_restrictions(
        config.static_rules_path,
        stands,
        flights,
    )

    print(f"  • Запрещенных назначений: {len(prohibited_assignments_data)}")
    print(f"  • Ограничений по соседству: {len(neighbor_restrictions_data)}")

    print("\nЗапуск Arhiplex solver...")
    result = arhiplex_solver(
        kk=config.solver_cnt_vs,
        flights=flights,
        stands=stands,
        priorities=priorities,
        prohibited_assignments_data=prohibited_assignments_data,
        neighbor_restrictions_data=neighbor_restrictions_data,
        airline_groups=airline_groups,
        config=config,
        time_limit_seconds=200,  # или config.time_limit если есть
        verbose=True
    )

    print("\n" + "="*60)
    print("РЕЗУЛЬТАТЫ ARHIPLEX")
    print("="*60)
    print(f"Статус: {result['status']}")
    print(f"Значение целевой функции: {result.get('objective_value', 'N/A')}")
    
    if 'timing' in result:
        print("\nВременная статистика:")
        for stage, time_val in result['timing'].items():
            if isinstance(time_val, (int, float)):
                print(f"  • {stage}: {time_val:.2f} сек")
    
    if result.get('num_assigned_flights'):
        print(f"\nНазначено рейсов: {result['num_assigned_flights']}")
    if result.get('num_used_stands'):
        print(f"Использовано стоянок: {result['num_used_stands']}")
    if result.get('num_tug_used'):
        print(f"Использовано буксиров: {result['num_tug_used']}")


@click.command()
@click.option('--method', default='cp-sat-tuned',
              type=click.Choice(['cp-sat', 'cp-sat-tuned', 'cp-sat-compare', 'scip', 'scip-tuned', 'scip-compare', 'agent', 'pyomo', 'highs', 'cbc', 
                                 'cp-sat-intervals', 'arhiplex']),
              help='Используемый алгоритм')
@click.option('--config-file', type=click.Path(exists=True),
              default='config.yaml',
              help='Путь к файлу конфигурации')
@click.option('--data-path', 
              help='Путь до директории с данными (переопределяет config)')
@click.option('--solver-cnt-vs',
              help='Количество ВС (переопределяет config)')
def run(method: str, config_file: str, data_path: str = None, 
        solver_cnt_vs: int = None):
    """
    python main.py --config-file="config.yaml" --method="archiplex" 
    """
    try:
        print(f"\nЗапуск программы...")
        print(f"Метод: {method}")
        print(f"Конфигурационный файл: {config_file}")
        
        # Загрузка конфигурации
        config = load_config(config_file)
        if data_path:
            print(f"Переопределение пути к данным: {data_path}")
            config.data_path = Path(data_path)
        if solver_cnt_vs:
            print(f"Переопределение количества ВС: {solver_cnt_vs}")
            config.solver_cnt_vs = int(solver_cnt_vs)
            
        # Валидация конфигурации
        print("\nПроверка конфигурации...")
        config.validate()
        
        # Создание директории для результатов
        print(f"\nПодготовка директории для результатов: {config.output_dir}")
        os.makedirs(config.output_dir, exist_ok=True)
        
        # Запуск выбранного метода
        if method == 'cp-sat':
            example_cp_sat(config)
        elif method == 'cp-sat-tuned':
            example_cp_sat_tuned(config)
        elif method == 'cp-sat-compare':
            example_cp_sat_compare(config)
        elif method == 'scip':
            example_scip(config)
        elif method == 'scip-tuned':
            example_scip_tuned(config)
        elif method == 'scip-compare':
            example_scip_compare(config)
        elif method == 'agent':
            example_Agent(config)
        elif method == 'cp-sat-intervals':
            example_cp_sat_intervals(config)
        elif method == 'pyomo':
            example_pyomo(config)
        elif method == 'cbc':
            example_cbc(config)
        elif method == 'highs':
            example_highs(config)
        elif method == 'arhiplex':
            example_arhiplex(config)

    except Exception as e:
        click.echo(f"\nОшибка: {str(e)}", err=True)
        raise e


if __name__ == "__main__":
    run()
