import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

# Load API Keys
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# Initialize Groq
client = OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")

# Initialize ChromaDB (Vector DB)
chroma_client = chromadb.PersistentClient(path="./resume_vector_db")
collection = chroma_client.get_collection(name="resumes_collection")

def search_candidates(query_text):
    """
    Searches the Vector DB for the top matches, then uses Groq to answer.
    """
    print(f"\n🔍 Searching Vector Database for: '{query_text}'...")
    
    # 1. Search ChromaDB for the Top 3 best matching resumes
    results = collection.query(
        query_texts=[query_text],
        n_results=3 # Only bring top 3 to save context window and tokens!
    )
    
    # Extract the retrieved texts and metadata
    retrieved_docs = results['documents'][0]
    retrieved_metadata = results['metadatas'][0]
    
    if not retrieved_docs:
        print("⚠️ No matching resumes found in the database.")
        return

    # 2. Format the retrieved data for Groq AI
    context_data = ""
    for i in range(len(retrieved_docs)):
        meta = retrieved_metadata[i]
        context_data += f"\n--- Candidate: {meta['name']} ({meta['current_role']}) ---\n"
        context_data += f"Email: {meta['email']} | File: {meta['source_file']}\n"
        context_data += f"Resume Text: {retrieved_docs[i][:1500]}...\n" # Sending first 1500 chars

    # 3. Ask Groq (Llama 3) to give the final answer
    print("🧠 Analyzing top matches with Groq AI...\n")
    prompt = f"""
    You are an expert Technical HR Assistant. The Hiring Manager asked: "{query_text}"
    
    Based ONLY on the following top candidate resumes retrieved from our database, answer the query.
    If the candidates do not fit the requirement, say so clearly. 
    Always mention the candidate's name, why they are a fit, and their source file.

    RETRIEVED CANDIDATES:
    {context_data}
    """

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a highly intelligent HR Assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        print("🤖 AI Assistant Response:")
        print("=" * 60)
        print(response.choices[0].message.content)
        print("=" * 60)
    except Exception as e:
        print(f"❌ API Error: {e}")

if __name__ == "__main__":
    print("\n💼 Welcome to the Enterprise RAG AI ATS!")
    print("💡 Type your requirement (e.g., 'Who has experience in Python?') or 'exit' to quit.\n")
    
    while True:
        user_input = input("🗣️ You (HR): ")
        if user_input.lower() in ['exit', 'quit', 'bye']:
            break
            
        search_candidates(user_input)