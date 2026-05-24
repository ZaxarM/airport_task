from dataclasses import dataclass, field
from pathlib import Path
from datetime import timedelta
from typing import Optional, Dict, Any
import os

@dataclass
class FigureSize:
    width: int = 12
    height: int = 6

@dataclass
class PlotConfig:
    figure_size: FigureSize = field(default_factory=lambda: FigureSize())#FigureSize()
    colormap: str = "tab20"
    grid_alpha: float = 0.7

    @classmethod
    def from_dict(cls, data: dict) -> 'PlotConfig':
        figure_size_data = data.get('figure_size', {})
        figure_size = FigureSize(**figure_size_data)
        return cls(
            figure_size=figure_size,
            colormap=data.get('colormap', "tab20"),
            grid_alpha=data.get('grid_alpha', 0.7)
        )

@dataclass
class Config:
    # Пути к данным
    data_path: Path
    dynamic_rules_file: str = "dynamic_rules.xlsx"#"dynamic_rules.xlsx"
    static_rules_file: str = "static_rules.xlsx"
    flights_file: str = "test_flights_input_data.xlsx"
    
    # Параметры оптимизации
    max_tugs: int = 30
    tug_duration: int = 10  # минуты
    time_horizon: int = 3   # дни
    time_step: int = 15     # минуты
    
    # Параметры solver'а
    solver_cnt_vs: int = 20
    is_parallel: bool = False
    time_limit: int = 300
    num_search_workers: int = max(1, (os.cpu_count() or 4) // 2)
    random_seed: int = 42
    relative_gap_limit: float = 0.01
    absolute_gap_limit: float = 0.0
    cp_model_presolve: bool = True
    cp_model_probing_level: int = 2
    linearization_level: int = 1
    search_branching: str = "PORTFOLIO"
    use_lns: bool = True
    use_feasibility_pump: bool = True
    max_deterministic_time: float = 0.0
    log_search_progress: bool = False
    use_neighbor_restrictions: bool = True
    use_tug_constraints: bool = True

    # Aggressive CP-SAT tuned-профиль (speed-first).
    cp_sat_tuned_profile: str = "aggressive"
    cp_sat_tuned_relative_gap: float = 0.03
    cp_sat_tuned_absolute_gap: float = 2.0
    cp_sat_tuned_max_deterministic_time: float = 0.0
    cp_sat_tuned_stop_after_first_solution: bool = False
    cp_sat_tuned_max_conflicts: int = 0
    cp_sat_tuned_max_quality_loss_pct: float = 1.5
    
    # Дополнительные параметры
    log_level: str = "INFO"
    output_dir: str = "results"
    
    # Временные параметры
    start_date: str = "2023-08-21 00:00:00"
    
    # Параметры визуализации
    plot: PlotConfig = None

    def __post_init__(self):
        # Преобразуем строковые пути в Path объекты
        self.data_path = Path(self.data_path)
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
            
        # Создаем конфиг для визуализации, если не предоставлен
        if self.plot is None:
            self.plot = PlotConfig(
                figure_size={"width": 12, "height": 6},
                colormap="tab20",
                grid_alpha=0.7
            )

    @property
    def dynamic_rules_path(self) -> Path:
        return self.data_path / self.dynamic_rules_file

    @property
    def static_rules_path(self) -> Path:
        return self.data_path / self.static_rules_file

    @property
    def flights_path(self) -> Path:
        return self.data_path / self.flights_file

    def validate(self) -> bool:
        """Проверка корректности конфигурации"""
        if not self.data_path.exists():
            raise ValueError(f"Data path does not exist: {self.data_path}")
        
        if not self.dynamic_rules_path.exists():
            raise ValueError(f"Dynamic rules file not found: {self.dynamic_rules_path}")
        
        if not self.static_rules_path.exists():
            raise ValueError(f"Static rules file not found: {self.static_rules_path}")
        
        if not self.flights_path.exists():
            raise ValueError(f"Flights file not found: {self.flights_path}")
        
        if self.solver_cnt_vs <= 0:
            raise ValueError(f"Invalid solver_cnt_vs value: {self.solver_cnt_vs}")
        
        return True

    @classmethod
    def from_dict(cls, config_dict: dict) -> 'Config':
        """Создание конфигурации из словаря"""
        # Обработка вложенного конфига для plot
        if 'plot' in config_dict:
            plot_dict = config_dict.pop('plot')
            plot_config = PlotConfig.from_dict(plot_dict)
            config_dict['plot'] = plot_config
            
        return cls(**config_dict)
