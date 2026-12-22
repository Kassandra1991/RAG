import json
from pathlib import Path




ROOT = Path(__file__).resolve().parents[1]


RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"




def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)




def save_json(data, file_path):
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)




def ingest_data(data, split):


    documents = []
    questions = []


    for paper_id, paper in data.items():


        title = paper["title"]


        # Extract abstract
        if paper.get("abstract"):


            documents.append({
                "document_id": f"{paper_id}_abstract",
                "paper_id": paper_id,
                "title": title,
                "section": "Abstract",
                "text": paper["abstract"],
                "split": split
            })


        # Extract research paper paragraphs
        for section_idx, section in enumerate(paper["full_text"]):


            section_name = section.get("section_name") or "Unknown"


            for paragraph_idx, paragraph in enumerate(
                section["paragraphs"]
            ):


                if not paragraph.strip():
                    continue


                documents.append({
                    "document_id": f"{paper_id}_{section_idx}_{paragraph_idx}",
                    "paper_id": paper_id,
                    "title": title,
                    "section": section_name,
                    "text": paragraph.strip(),
                    "split": split
                })


        # Extract evaluation questions and answers
        for qa in paper["qas"]:


            questions.append({
                "question_id": qa["question_id"],
                "paper_id": paper_id,
                "question": qa["question"],
                "answers": [
                    item["answer"]
                    for item in qa["answers"]
                ],
                "split": split
            })


    return documents, questions




def main():


    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


    splits = ["train", "dev", "test"]


    for split in splits:


        file_path = RAW_DIR / f"qasper-{split}-v0.3.json"


        data = load_json(file_path)


        documents, questions = ingest_data(data, split)


        save_json(
            documents,
            PROCESSED_DIR / f"{split}_documents.json"
        )


        save_json(
            questions,
            PROCESSED_DIR / f"{split}_questions.json"
        )


        print(f"\n{split.upper()} DATASET")
        print(f"Research papers: {len(data)}")
        print(f"Documents: {len(documents)}")
        print(f"Questions: {len(questions)}")




if __name__ == "__main__":
    main()