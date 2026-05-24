import pandas as pd


def load_prohibited_assignments(filepath: str, stands, flights):
    df = pd.read_excel(filepath, sheet_name="AC_stand_accept_rule")
    accepted_assignments = {
        (row["AC_stand_code"], row["AC_Synchron_code"]) for _, row in df.iterrows()}
    all_combinations = {(stand.AC_stand_code, flight.AC_Synchron_code)
                        for stand in stands for flight in flights}
    return all_combinations - accepted_assignments


def load_neighbor_restrictions(filepath: str, flights):
    df = pd.read_excel(filepath, sheet_name="stand_dependencies")
    restrictions = set()
    for _, row in df.iterrows():
        occupied_stand = row["occupied_stand"]
        blocked_stands = eval(row["AC_aircraft_blocked_to_stay_at_AC"])
        for blocked_stand, aircraft_codes in blocked_stands:
            for flight in flights:
                if flight.AC_Synchron_code in aircraft_codes:
                    restrictions.add((occupied_stand, blocked_stand))
    return restrictions
