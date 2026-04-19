import pandas as pd
import random
import json

from templates import comparative_templates, elimination_templates

df = pd.read_csv("entity_region_mapping (1).csv")

TARGET = 20000

dataset = []

categories = df["category"].unique()

while len(dataset) < TARGET:

    category = random.choice(categories)

    cat_df = df[df["category"] == category]

    if len(cat_df) < 5:
        continue

    qtype = random.choice(["comparative","elimination"])

    if qtype == "comparative":

        rowA,rowB = random.sample(list(cat_df.index),2)

        entityA = df.loc[rowA,"entity"]
        regionA = df.loc[rowA,"region"]

        entityB = df.loc[rowB,"entity"]
        regionB = df.loc[rowB,"region"]

        template = random.choice(comparative_templates)

        question = template.format(
            entityA=entityA,
            regionA=regionA,
            entityB=entityB
        )

        region_pool = list(cat_df["region"].unique())

        if len(region_pool) < 4:
            continue

        wrong = [r for r in region_pool if r != regionB]

        options = random.sample(wrong,3) + [regionB]

        random.shuffle(options)

        answer = regionB

    else:

        regionX = random.choice(cat_df["region"].unique())

        region_df = cat_df[cat_df["region"]==regionX]
        other_df = cat_df[cat_df["region"]!=regionX]

        if len(region_df) < 3 or len(other_df) < 1:
            continue

        template = random.choice(elimination_templates)

        question = template.format(regionX=regionX)

        wrong = random.sample(list(region_df["entity"]),3)
        correct = random.choice(list(other_df["entity"]))

        options = wrong + [correct]

        random.shuffle(options)

        answer = correct

    dataset.append({
        "type":qtype,
        "category":category,
        "question":question,
        "options":options,
        "answer":answer
    })


df_out = pd.DataFrame(dataset)

df_out["options"] = df_out["options"].apply(json.dumps)

df_out.to_csv("sanskriti_L3_20k.csv",index=False)

print("Generated:",len(df_out))