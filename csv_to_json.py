import pandas as pd


df = pd.read_csv('quest.csv', sep='|')

# clean columns
for col in df.columns:
    if df[col].dtype == "str":
        df[col] = df[col].str.strip()
        df[col] = df[col].str.replace('"', '')
    # print(df[col])

df.to_json('quest_converted.json', orient='records', indent=4)

print("Conversion completed!")