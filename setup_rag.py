import json
import chromadb
import os

def setup_vector_database():
    print("🚀 Initializing Vector Database (ChromaDB)...")
    
    # 1. Create a persistent database folder in your project
    db_path = "./resume_vector_db"
    chroma_client = chromadb.PersistentClient(path=db_path)
    
    # 2. Create a 'collection' (like a table in SQL)
    collection = chroma_client.get_or_create_collection(name="resumes_collection")
    
    # 3. Load your JSON data
    json_file = "master_resume_data.json"
    if not os.path.exists(json_file):
        print(f"❌ Error: {json_file} not found! Please run bulk_processor.py first.")
        return

    with open(json_file, "r", encoding="utf-8") as f:
        resumes_data = json.load(f)

    print(f"📂 Found {len(resumes_data)} resumes. Converting to Vectors...")
    
    documents = []
    metadatas = []
    ids = []

    for idx, resume in enumerate(resumes_data):
        # The actual text we want the AI to search through
        text_content = resume.get("full_resume_text", "")
        if not text_content:
            continue
            
        documents.append(text_content)
        
        # Metadata (Extra info so we know who the resume belongs to)
        metadatas.append({
            "name": resume.get("name", "Unknown"),
            "email": resume.get("email", "N/A"),
            "current_role": resume.get("current_role", "N/A"),
            "source_file": resume.get("source_file", "N/A")
        })
        
        # Unique ID for each resume
        ids.append(f"candidate_{idx}")

    # 4. Insert into ChromaDB (It will automatically convert text to embeddings!)
    if documents:
        # Note: On the first run, it might take 1-2 minutes to download a tiny AI model 
        # to convert text to vectors. It will be instant from the second time.
        collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print("✅ Success: All resumes have been embedded and saved to Vector DB!")
    else:
        print("⚠️ No valid text found to insert.")

if __name__ == "__main__":
    setup_vector_database()