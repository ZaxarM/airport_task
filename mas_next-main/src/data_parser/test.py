import pandas as pd

path = 'data/test_flights_input_data.xlsx'
df = pd.read_excel(path)

print(df.head())
print(df.columns.to_list())



