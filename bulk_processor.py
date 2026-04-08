import os
import json
import time
import fitz  # PyMuPDF
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    print("❌ Error: GROQ_API_KEY not found in .env file.")
    exit()

# Initialize Groq client
client = OpenAI(
    api_key=groq_api_key,
    base_url="https://api.groq.com/openai/v1"
)

def extract_text_from_pdf(pdf_path):
    """Extracts raw text from a given PDF file."""
    text = ""
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text()
        return text
    except Exception as e:
        print(f"⚠️ Warning: Could not read {pdf_path} - {e}")
        return None

def parse_with_groq(text):
    """Sends text to Groq API and returns structured JSON."""
    prompt = """
    You are an expert Technical HR Assistant. Analyze the provided resume text and extract the information.
    Respond STRICTLY with a valid JSON object using this exact schema:
    {
      "name": "string",
      "email": "string",
      "phone": "string",
      "total_experience_years": float,
      "core_skills": ["string"],
      "portfolio_links": ["string"],
      "current_role": "string"
    }
    """
    
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Resume Text:\n{text}"}
            ],
            temperature=0.1
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"⚠️ API Error during parsing: {e}")
        return None

def process_bulk_folder(folder_path):
    """Iterates through all PDFs in a folder, processes them, and saves the results."""
    print(f"\n🚀 Starting Bulk Processing for folder: '{folder_path}'\n")
    
    if not os.path.exists(folder_path):
        print(f"❌ Error: The folder '{folder_path}' does not exist.")
        return

    all_parsed_resumes = []
    success_count = 0
    fail_count = 0

    # Loop through every file in the folder
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            pdf_path = os.path.join(folder_path, filename)
            print(f"📄 Processing: {filename}...")
            
            # 1. Extract Text
            text = extract_text_from_pdf(pdf_path)
            
            if text and text.strip():
                # 2. Parse with AI
                parsed_data = parse_with_groq(text)
                
                if parsed_data:
                    # Add filename for reference
                    parsed_data["source_file"] = filename 
                    
                    # 🚀 NEW: पूरा का पूरा रेज़्यूमे टेक्स्ट भी JSON में सेव कर दो!
                    parsed_data["full_resume_text"] = text 
                    
                    all_parsed_resumes.append(parsed_data)
                    success_count += 1
                    print("   ✅ Done!")
                else:
                    fail_count += 1
                    print("   ❌ Failed at AI Parsing.")
            else:
                fail_count += 1
                print("   ❌ Failed: No text found in PDF.")
            
            # Small delay to prevent hitting API Rate Limits on Groq
            time.sleep(1) 

    # Save all results into a single Master JSON file
    output_file = "master_resume_data.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_parsed_resumes, f, indent=4, ensure_ascii=False)

    print("\n" + "="*40)
    print("🎯 BULK PROCESSING COMPLETE!")
    print(f"✅ Successfully processed: {success_count} resumes")
    print(f"❌ Failed to process: {fail_count} resumes")
    print(f"📁 All data saved to: {output_file}")
    print("="*40 + "\n")

if __name__ == "__main__":
    # Name of the folder containing all resumes
    target_folder = "resumes" 
    process_bulk_folder(target_folder)