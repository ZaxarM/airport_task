import pandas as pd

from typing import List
from .dataclass import *
from .additional_func import *


def load_flight_data(filepath: str) -> List[Flight]:
    df = pd.read_excel(filepath)
    df = df[df['apron_flights_pair_index'].notnull()]
    df['first_index'] = df.index.values
    df['last_index'] = df['apron_flights_pair_index'].apply(
        eval).apply(lambda x: x[1])
    df = pd.merge(df,
                  df[['first_index',
                      'handling_stop_time']],
                  left_on='last_index',
                  right_on='first_index',
                  suffixes=('',
                            '_end'))
    airline_groups = load_airline_groups("data/dynamic_rules.xlsx")

    def find_airline(flight_code):
        for group in airline_groups:
            if flight_code in group.airlines:
                return group.airline_group_name
        return "Unknown"

    # for flight in df:
    #    airline = find_airline(flight.flight_AL_code)
    #    params = {
    #        "flight_AL_code": flight.flight_AL_code,
    #        "airline": flight.airline,
    #        "start_time": flight.start_time,
    #        "end_time": flight.end_time,
    #        'flight_terminal': flight.flight_terminal,
    #    }

    return [
        Flight(
            row["flight_AL_code"],
            find_airline(row["flight_AL_code"]),
            str(row["AC_Synchron_code"]),
            row["handling_start_time"],
            row["handling_stop_time_end"],
            row["flight_terminal"]) for _,
        row in df.iterrows()]


def load_airline_groups(filepath: str) -> List[AirlineGroup]:
    df = pd.read_excel(filepath, sheet_name="airline_groups")
    return [
        AirlineGroup(row["airline_group_name"], eval(row["airlines"]))
        for _, row in df.iterrows()
    ]


def load_stand_data(filepath: str) -> List[StandData]:
    df = pd.read_excel(filepath, sheet_name="AC_stands")
    stand_tows = load_stand_tows("data/static_rules.xlsx")
    stands = []
    for _, stand in df.iterrows():
        # print(stand)
        matching_tow = next(
            (tow for tow in stand_tows if tow.AC_stand == stand.AC_stand_name), None)
        if matching_tow:
            stands.append(
                (stand["AC_stand_name"],
                 stand["AC_stand_code"],
                 stand["RMS_traffic_network_point_code"],
                 stand["AC_type_name"],
                 matching_tow.arr_tow,
                 matching_tow.dep_tow))
    return [
        StandData(row[0],
                  row[1],
                  row[2],
                  row[3],
                  row[4],
                  row[5])
        for row in stands
    ]


def load_stand_tows(filepath: str) -> List[StandTow]:
    df = pd.read_excel(filepath, sheet_name="stand_towing_needs")
    return [
        StandTow(row["AC_stand"], row["arr_tow"], row["dep_tow"])
        for _, row in df.iterrows()
    ]


def load_stand_priorities(filepath: str) -> List[StandPriority]:
    df = pd.read_excel(filepath, sheet_name='stand_priorities')
    return [
        StandPriority(
            terminal=row.get('terminal'),
            stand_group_name=row.get('Stand_group_name'),
            airline=row.get('airline'),
            grade=row.get('grade', 0),
        )
        for _, row in df.iterrows()
    ]
