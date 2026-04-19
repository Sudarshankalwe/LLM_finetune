import json

with open("data/processed/movie_dataset.json") as f:
    data = json.load(f)

formatted = []

for row in data:
    #  CHANGE THESE BASED ON YOUR DATASET COLUMNS
    title = str(row.get("title", "")).strip()
    genres = str(row.get("genres", "")).strip()

    # Skip bad rows
    if not title or not genres:
        continue

    text = f"<|user|>\nTell me about the movie {title}\n<|assistant|>\n{genres}"

    formatted.append({"text": text})

# Save as JSONL
with open("data/processed/train.json", "w", encoding="utf-8") as f:
    for item in formatted:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"✅ Created {len(formatted)} training samples")