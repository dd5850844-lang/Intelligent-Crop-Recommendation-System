
import pandas as pd

input_file = "data/crop_recommendation_36_indian_regions_no_duplicates.csv"
output_file = "data/crop_recommendation_79_classes.csv"

df = pd.read_csv(input_file)

label_mapping = {
    "black_gram": "blackgram",
    "chickpeas": "chickpea",
    "kidney_beans": "kidneybeans",
    "moth_beans": "mothbeans",
    "pigeon_pea": "pigeonpea",
    "pigeonpeas": "pigeonpea"
}

df["label"] = df["label"].replace(label_mapping)

df.to_csv(output_file, index=False)

print("Label standardization completed!")
print("Total records:", len(df))
print("Total crop classes:", df["label"].nunique())
print("\nCrop distribution:")
print(df["label"].value_counts().sort_index())
print("\nSaved file:", output_file)
