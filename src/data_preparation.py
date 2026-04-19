import json
import os
import shutil
from pathlib import Path

import pandas as pd

_SUPPORTED_RAW_EXTENSIONS = {".xlsx", ".xls", ".csv", ".pdf", ".json", ".docx"}


def convert_to_json(input_path, output_path):
    file_ext = Path(input_path).suffix.lower()

    if file_ext in {".xlsx", ".xls"}:
        df = pd.read_excel(input_path)
        df.to_json(output_path, orient="records", indent=2)
        print(f"✅ Excel converted: {output_path}")

    elif file_ext == ".csv":
        df = pd.read_csv(input_path, encoding="latin1")
        df.to_json(output_path, orient="records", indent=2)
        print(f"✅ CSV converted: {output_path}")

    elif file_ext == ".pdf":
        from PyPDF2 import PdfReader

        reader = PdfReader(input_path)
        data = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                data.append({
                    "page": i + 1,
                    "content": text.strip()
                })

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"✅ PDF converted: {output_path}")

    elif file_ext == ".docx":
        from docx import Document

        document = Document(input_path)
        paragraphs = []

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if text:
                paragraphs.append(text)

        for table in document.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    paragraphs.append("\t".join(row_text))

        output_data = [{"text": "\n".join(paragraphs)}]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"✅ DOCX converted: {output_path}")

    elif file_ext == ".json":
        shutil.copy2(input_path, output_path)
        print(f"✅ JSON copied: {output_path}")

    else:
        print(f"❌ Unsupported file type: {file_ext}")


def load_json_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = json.load(f)

    if isinstance(content, dict):
        if isinstance(content.get("data"), list):
            return content["data"]
        return [content]

    if isinstance(content, list):
        return content

    return []


def format_training_items(records):
    formatted = []

    for row in records:
        if not isinstance(row, dict):
            continue

        text_value = row.get("text")
        if isinstance(text_value, str) and text_value.strip():
            formatted.append({"text": text_value.strip()})
            continue

        title = str(row.get("title", "")).strip()
        genres = str(row.get("genres", "")).strip()

        if title and genres:
            item_text = f"<|user|>\nTell me about the movie {title}\n<|assistant|>\n{genres}"
            formatted.append({"text": item_text})
            continue

    return formatted


def build_train_file(processed_folder, output_file):
    processed_path = Path(processed_folder)
    processed_path.mkdir(parents=True, exist_ok=True)

    all_records = []
    for json_file in sorted(processed_path.glob("*.json")):
        if json_file.resolve() == Path(output_file).resolve():
            continue

        try:
            records = load_json_file(json_file)
        except json.JSONDecodeError:
            print(f"❌ Skipping invalid JSON: {json_file}")
            continue

        all_records.extend(records)

    training_items = format_training_items(all_records)

    with open(output_file, "w", encoding="utf-8") as f:
        for item in training_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ Created training file: {output_file} ({len(training_items)} samples)")
    return len(training_items)


def process_raw_folder(input_folder, output_folder):
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Raw data folder does not exist: {input_folder}")

    count = 0
    for input_file in sorted(input_path.iterdir()):
        if not input_file.is_file():
            continue

        if input_file.suffix.lower() not in _SUPPORTED_RAW_EXTENSIONS:
            print(f"⚠️  Skipped unsupported file: {input_file.name}")
            continue

        output_file = output_path / (input_file.stem + ".json")
        convert_to_json(str(input_file), str(output_file))
        count += 1

    print(f"✅ Processed {count} raw files from {input_folder}")
    return count


def prepare_training_data(raw_folder="data/raw", processed_folder="data/processed", train_file="data/processed/train.json"):
    process_raw_folder(raw_folder, processed_folder)
    return build_train_file(processed_folder, train_file)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare raw data and build a train.json file.")
    parser.add_argument("--raw", default="data/raw", help="Raw input folder")
    parser.add_argument("--processed", default="data/processed", help="Processed output folder")
    parser.add_argument("--train", default="data/processed/train.json", help="Output train JSONL file")
    args = parser.parse_args()

    prepare_training_data(args.raw, args.processed, args.train)
