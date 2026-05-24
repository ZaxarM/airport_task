from dataclasses import dataclass
from typing import List, Optional
from datetime import datetime, timedelta


@dataclass
class Flight:
    flight_AL_code: str
    airline: str
    AC_Synchron_code: str
    start_time: int
    end_time: int
    flight_terminal: str


@dataclass
class AirlineGroup:
    airline_group_name: str
    airlines: List[str]


@dataclass
class StandData:
    stand_name: str
    AC_stand_code: str
    stand_group: str
    AC_type_name: str
    arr_tow: int
    dep_tow: int


@dataclass
class StandTow:
    AC_stand: str
    arr_tow: int
    dep_tow: int


@dataclass
class InputData:
    flights: List[Flight]
    airline_groups: List[AirlineGroup]
    stands: List[StandData]
    stand_tows: List[StandTow]


@dataclass
class StandPriority:
    terminal: Optional[str]
    stand_group_name: Optional[str]
    airline: Optional[str]
    grade: int

