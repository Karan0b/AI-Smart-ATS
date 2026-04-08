import os
import sys
import json
import subprocess
import streamlit as st
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

# 1. Load API Keys
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("❌ Error: GROQ_API_KEY not found in .env file.")
    st.stop()

# Initialize Groq Client
client = OpenAI(api_key=groq_api_key, base_url="https://api.groq.com/openai/v1")

# 2. Initialize ChromaDB
@st.cache_resource
def get_db_collection():
    chroma_client = chromadb.PersistentClient(path="./resume_vector_db")
    return chroma_client.get_collection(name="resumes_collection")

collection = get_db_collection()

# ==========================================
# 🎨 UI: CUSTOM BRANDING
# ==========================================
st.set_page_config(page_title="NexGen ATS", page_icon="🚀", layout="wide")

st.title("🚀 NexGen Smart ATS Dashboard")
st.markdown("*Powered by Enterprise RAG & Groq AI*")

# --- SIDEBAR ---
with st.sidebar:
    st.header("📊 Database Status")
    try:
        count = collection.count()
        st.success(f"✅ {count} Resumes in Database")
    except:
        st.warning("Database not initialized.")
    
    st.markdown("---")
    
    # 📤 DRAG & DROP UPLOAD
    st.header("📤 Upload New Resumes")
    uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed")
    
    if uploaded_files:
        if st.button("💾 Save & Update Database", use_container_width=True):
            with st.spinner("Processing new resumes... Please wait! ⏳"):
                if not os.path.exists("resumes"):
                    os.makedirs("resumes")
                    
                for file in uploaded_files:
                    file_path = os.path.join("resumes", file.name)
                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())
                
                try:
                    subprocess.run([sys.executable, "bulk_processor.py"], check=True)
                    subprocess.run([sys.executable, "setup_rag.py"], check=True)
                    st.success("✅ Database updated successfully!")
                    st.cache_resource.clear() 
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error updating database: {e}")

    st.markdown("---")
    
    # QUICK FILTERS
    st.header("⚡ Quick UI Filters")
    selected_role = st.selectbox("Target Role", ["Any", "Python Developer", "Data Analyst", "ML Engineer", "Java Developer"])
    experience_level = st.radio("Experience Level", ["Any", "Fresher", "Mid Level", "Senior"])
    
    if st.button("🔍 Apply UI Filters", use_container_width=True):
        st.session_state.filter_trigger = f"Show me {experience_level} candidates for {selected_role} role."

    st.markdown("---")
    
    # CLEAR CHAT
    st.header("⚙️ Settings")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ==========================================
# 📑 TABS: CHAT vs JD MATCHER
# ==========================================
tab1, tab2 = st.tabs(["💬 Smart Chat Search", "🎯 JD Matcher (Scoring)"])

# --- TAB 1: SMART CHAT ---
with tab1:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history with new Candidate Cards UI
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # 📇 NEW UI: CANDIDATE CARDS (History)
            if "cards_data" in msg and msg["cards_data"]:
                st.markdown("### 🏆 Top Matched Profiles")
                cols = st.columns(len(msg["cards_data"]))
                for j, card in enumerate(msg["cards_data"]):
                    with cols[j]:
                        with st.container(border=True): # Creates a beautiful box
                            st.subheader(f"👤 {card['name']}")
                            st.caption(f"💼 {card['role']}")
                            st.markdown(f"📧 `{card['email']}`")
                            
                            file_path = os.path.join("resumes", card['file'])
                            if os.path.exists(file_path):
                                with open(file_path, "rb") as pdf:
                                    st.download_button(label=f"⬇️ View Resume", data=pdf, file_name=card['file'], key=f"hist_btn_{i}_{j}", use_container_width=True)

    user_query = st.chat_input("Ask about candidates...")
    if "filter_trigger" in st.session_state and st.session_state.filter_trigger:
        user_query = st.session_state.filter_trigger
        st.session_state.filter_trigger = ""

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"): 
            st.markdown(user_query)
            
        with st.chat_message("assistant"):
            with st.spinner("Analyzing resumes..."):
                results = collection.query(query_texts=[user_query], n_results=3)
                docs, metas = results['documents'][0], results['metadatas'][0]
                
                if docs:
                    context = "\n".join([f"Name: {m['name']}\nText: {d[:1000]}" for d, m in zip(docs, metas)])
                    prompt = f"Hiring Manager: {user_query}\n\nResumes:\n{context}\n\nAnswer the manager's query accurately."
                    
                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile", 
                        messages=[{"role": "user", "content": prompt}]
                    ).choices[0].message.content
                    
                    st.markdown(response)
                    
                    # Deduplicate metadata to create Cards
                    seen_files = set()
                    cards_data = []
                    for m in metas:
                        if m['source_file'] not in seen_files:
                            seen_files.add(m['source_file'])
                            cards_data.append({
                                "name": m.get('name', 'Unknown'),
                                "role": m.get('current_role', 'N/A'),
                                "email": m.get('email', 'N/A'),
                                "file": m.get('source_file')
                            })

                    # 📇 NEW UI: CANDIDATE CARDS (Current)
                    if cards_data:
                        st.markdown("### 🏆 Top Matched Profiles")
                        cols = st.columns(len(cards_data))
                        for j, card in enumerate(cards_data):
                            with cols[j]:
                                with st.container(border=True): # Creates a beautiful box
                                    st.subheader(f"👤 {card['name']}")
                                    st.caption(f"💼 {card['role']}")
                                    st.markdown(f"📧 `{card['email']}`")
                                    
                                    file_path = os.path.join("resumes", card['file'])
                                    if os.path.exists(file_path):
                                        with open(file_path, "rb") as pdf:
                                            st.download_button(label=f"⬇️ View Resume", data=pdf, file_name=card['file'], key=f"cur_btn_{len(st.session_state.messages)}_{j}", use_container_width=True)

                    # Save to history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response, 
                        "cards_data": cards_data
                    })
                else:
                    st.warning("No matching candidates found.")

# --- TAB 2: JD MATCHER (SCORING) ---
with tab2:
    st.header("🎯 Resume Scoring against Job Description")
    jd_input = st.text_area("Paste the Job Description (JD) here:", height=200, placeholder="e.g. We are looking for a Python Developer...")
    num_to_score = st.slider("How many top candidates to score?", 1, 5, 3)

    if st.button("🚀 Analyze & Score Resumes"):
        if jd_input:
            with st.spinner("Scoring candidates... this might take a moment."):
                results = collection.query(query_texts=[jd_input], n_results=num_to_score)
                docs, metas = results['documents'][0], results['metadatas'][0]

                scoring_prompt = f"""
                Analyze the following candidates against this Job Description:
                JD: {jd_input}

                For each candidate, provide a Match Score (0 to 100).
                Respond STRICTLY in a JSON array format like this:
                [
                  {{"name": "Name", "score": 85, "reason": "Reason for score", "missing": ["skill1", "skill2"], "file": "filename.pdf"}}
                ]
                """
                candidates_text = "\n".join([f"Name: {m['name']}\nResume: {d[:2000]}" for d, m in zip(docs, metas)])
                
                try:
                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": "You are a professional HR analyst. Output JSON only."},
                            {"role": "user", "content": scoring_prompt + "\n\nCandidates:\n" + candidates_text}
                        ]
                    )
                    
                    scores_data = json.loads(response.choices[0].message.content)
                    scores_list = scores_data.get("candidates", list(scores_data.values())[0] if isinstance(scores_data, dict) and not "candidates" in scores_data else scores_data)

                    for candidate in scores_list:
                        with st.expander(f"⭐ {candidate['score']}% - {candidate['name']}"):
                            col1, col2 = st.columns([1, 2])
                            with col1:
                                st.metric("Match Score", f"{candidate['score']}%")
                                st.progress(candidate['score'] / 100)
                            with col2:
                                st.write(f"**Why:** {candidate['reason']}")
                                st.write(f"**Missing Skills:** {', '.join(candidate['missing'])}")
                            
                            file_path = os.path.join("resumes", candidate['file'])
                            if os.path.exists(file_path):
                                with open(file_path, "rb") as pdf:
                                    st.download_button(label=f"⬇️ Download", data=pdf, file_name=candidate['file'], key=f"score_{candidate['name']}")
                except Exception as e:
                    st.error(f"Error during scoring: {e}")
        else:
            st.warning("Please paste a Job Description first.")