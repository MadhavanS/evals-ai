import json
import pandas as pd

# Load the csv file
data = pd.read_csv('quest.csv', sep='|')
inputs = data['input'].tolist()
print(inputs)

# To load an json
# with open('quest.json', 'r') as file:
#     file_read = json.load(file)
#     print(file_read)