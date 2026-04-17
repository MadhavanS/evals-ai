import json

from bert_score import score


# load json file
with open('quest.json', 'r') as file:
    dataset = json.load(file)

actual_outputs = [
    "Paris",
    "Imagine you’re holding a ball and you let it go… it falls to the ground, right? That’s because of gravity. It’s like an invisible force that pulls everything towards the Earth.",
    "ICC Men's Cricket World Cup in 2011 was won by India.",
    "Blue whale",
    "Fold a piece of paper in half lengthwise, then fold the top corners down to the center crease, and finally fold the wings down to make a paper airplane.",
    "Process of which green plants use sunlight to convert carbon dioxide and water into glucose and oxygen is called photosynthesis.",
    "Donald Trump",
    "Area of a circle is calculated using the formula A = πr^2, where A is the area and r is the radius.",
    "2010",
    "Mango"
]

# Get the ground truth from your json
references = [item["expected_output"] for item in dataset]

# calculate score
P, R, F1 = score(actual_outputs, references, lang="en")

for i, row in enumerate(dataset):
    print(f"Q: {row['input']}")
    print(f"Score: {F1[i].item():.4f}\n")