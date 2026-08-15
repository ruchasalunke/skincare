import os
import psycopg
import base64
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
load_dotenv()

app = FastAPI(title="Skincare AI Engine")
class SkincareRequest(BaseModel):
    skin_type: str
    ingredient_text: str

DB_URL = os.getenv("DATABASE_URL")
AI_KEY = os.getenv("GEMINI_API_KEY")

embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=AI_KEY
)

embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=AI_KEY
)

# NEW: Initialize the text-generating brain
# Initialize the text-generating brain
llm = ChatGoogleGenerativeAI(
    model="gemini-3.7-flash",
    google_api_key=AI_KEY,
    temperature=0.2 
)

def get_db_connection():
    return psycopg.connect(
        dbname="skincaredb",
        user="admin",
        password="secretpassword",
        host="localhost",
        port=5432
    )

# 1. Setup Table & Seed Knowledge Base
@app.post("/seed-database")
def seed_database():
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Ensure pgvector extension exists
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        
        # Create table for dermatological rules with 3072 dimensions
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ingredient_knowledge (
                id SERIAL PRIMARY KEY,
                ingredient_name VARCHAR(100),
                content TEXT,
                skin_type_match TEXT,
                irritation_risk TEXT,
                embedding vector(3072)
            );
        """)
        
        # Sample dermatological knowledge base entries
        knowledge_entries = [
            {
                "ingredient_name": "Salicylic Acid",
                "content": "Salicylic Acid (BHA) penetrates lipid layers to unclog pores and reduce sebum. Excellent for oily and acne-prone skin. Can cause dryness or peeling on sensitive skin.",
                "skin_type_match": "Oily, Acne-Prone",
                "irritation_risk": "Moderate on Dry/Sensitive skin"
            },
            {
                "ingredient_name": "Retinol",
                "content": "Retinol accelerates cell turnover and boosts collagen. Highly effective for anti-aging and texture. Commonly causes purging, redness, and flaking; avoid mixing with strong AHAs/BHAs or on compromised skin barriers.",
                "skin_type_match": "Normal, Oily, Mature",
                "irritation_risk": "High for Sensitive skin or active barrier damage"
            },
            {
                "ingredient_name": "Hyaluronic Acid",
                "content": "Hyaluronic Acid is a powerful humectant that draws water into the skin. Highly compatible across all skin types, including highly sensitive and eczema-prone skin.",
                "skin_type_match": "All, Dry, Sensitive",
                "irritation_risk": "Extremely Low"
            },
            {
                "ingredient_name": "Fragrance / Parfum",
                "content": "Synthetic and natural fragrances contain volatile compounds. Known primary trigger for contact dermatitis, barrier breakdown, and allergic sensitization.",
                "skin_type_match": "None",
                "irritation_risk": "High for Sensitive, Reactive, or Eczema-prone skin"
            }
        ]
        
        for entry in knowledge_entries:
            # Generate embedding for the full description
            vector = embeddings_model.embed_query(entry["content"])
            
            cursor.execute("""
                INSERT INTO ingredient_knowledge (ingredient_name, content, skin_type_match, irritation_risk, embedding)
                VALUES (%s, %s, %s, %s, %s::vector);
            """, (
                entry["ingredient_name"],
                entry["content"],
                entry["skin_type_match"],
                entry["irritation_risk"],
                vector
            ))
            
        conn.commit()
        cursor.close()
        conn.close()
        
        return {"status": "Success", "message": f"Seeded {len(knowledge_entries)} dermatological rules into PGVector."}
    except Exception as e:
        return {"status": "Error", "error_message": str(e)}

# 2. Vector Similarity Search
@app.post("/search-knowledge")
def search_knowledge(query: str, top_k: int = 2):
    try:
        # Step A: Embed the search query
        query_vector = embeddings_model.embed_query(query)
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Step B: Perform Cosine Distance Search in PGVector
        cursor.execute("""
            SELECT ingredient_name, content, skin_type_match, irritation_risk,
                   (embedding <=> %s::vector) AS distance
            FROM ingredient_knowledge
            ORDER BY distance ASC
            LIMIT %s;
        """, (query_vector, top_k))
        
        results = cursor.fetchall()
        cursor.close()
        conn.close()
        
        matched_records = []
        for row in results:
            matched_records.append({
                "ingredient": row[0],
                "content": row[1],
                "recommended_for": row[2],
                "irritation_risk": row[3],
                "similarity_distance": round(float(row[4]), 4)
            })
            
        return {
            "query": query,
            "matched_records": matched_records
        }
    except Exception as e:
        return {"status": "Error", "error_message": str(e)}

# 3. Full RAG Generation Pipeline
@app.post("/generate-compatibility-report")
def generate_report(request: SkincareRequest):
    try:
        # Step A: Embed the ingredients to find relevant database facts
        query_vector = embeddings_model.embed_query(request.ingredient_text)
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Retrieve the top 3 most relevant safety facts
        cursor.execute("""
            SELECT ingredient_name, content, irritation_risk
            FROM ingredient_knowledge
            ORDER BY embedding <=> %s::vector ASC
            LIMIT 3;
        """, (query_vector,))
        
        db_results = cursor.fetchall()
        cursor.close()
        conn.close()
        
        # Step B: Format the database records into a readable string for the AI
        retrieved_context = ""
        for row in db_results:
            retrieved_context += f"- {row[0]}: {row[1]} (Risk: {row[2]})\n"
            
        # Step C: Give the AI strict instructions (The Prompt)
        prompt_template = PromptTemplate.from_template("""
        You are an expert dermatological AI. Analyze the user's skin compatibility with the provided ingredients. 
        You MUST base your safety warnings ONLY on the 'Database Facts' provided below. Do not invent warnings.
        
        User Skin Profile: {skin_type}
        Ingredients in Product: {ingredients}
        
        Database Facts (Verified by Dermatologists):
        {context}
        
        Write a brief, professional 'Dynamic Compatibility Score' and explain any specific risks for their skin type based on the facts.
        """)
        
        formatted_prompt = prompt_template.format(
            skin_type=request.skin_type,
            ingredients=request.ingredient_text,
            context=retrieved_context
        )
        
        # Step D: Generate the final AI response
        ai_response = llm.invoke(formatted_prompt)
        
        return {
            "user_profile": request.skin_type,
            "ingredients_analyzed": request.ingredient_text,
            "database_facts_used": db_results,
            "ai_compatibility_report": ai_response.content
        }
        
    except Exception as e:
        return {"status": "Error", "error_message": str(e)}    

# 4. Vision OCR: Extract Ingredients from Image
@app.post("/extract-ingredients")
async def extract_ingredients(image: UploadFile = File(...)):
    try:
        # Step A: Read the image file the user uploaded
        image_bytes = await image.read()
        
        # Step B: Convert the image into a base64 string so we can send it over the internet to Gemini
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")
        
        # Step C: Create the Multimodal Message
        # We pass both our instructions and the image to the AI simultaneously
        message = HumanMessage(
            content=[
                {
                    "type": "text", 
                    "text": "You are a skincare ingredient extractor. Read the text on this label and extract ONLY the list of ingredients. Return them as a clean, comma-separated list. Do not include any introductory text, warnings, or other marketing copy."
                },
                {
                    "type": "image_url", 
                    "image_url": {"url": f"data:{image.content_type};base64,{image_base64}"}
                }
            ]
        )
        
        # Step D: Send it to Gemini
        response = llm.invoke([message])
        
        # Handle LangChain's multimodal return format (sometimes a list, sometimes a string)
        raw_content = response.content
        if isinstance(raw_content, list):
            # If it's a list, grab the text from the first item
            if isinstance(raw_content[0], dict) and "text" in raw_content[0]:
                extracted_text = raw_content[0]["text"]
            else:
                extracted_text = str(raw_content[0])
        else:
            extracted_text = str(raw_content)
            
        return {
            "filename": image.filename,
            "extracted_ingredients": extracted_text.strip()
        }

    except Exception as e:
        return {"status": "Error", "error_message": str(e)}    