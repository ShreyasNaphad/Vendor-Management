!pip install -q qdrant-client sentence-transformers groq langchain langchain-groq faker pandas

print("Libraries installed!")

# STEP 2: SETUP & IMPORTS


import os
from google.colab import userdata
import json
import random
from datetime import datetime, timedelta

import pandas as pd
from faker import Faker

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

from langchain_groq import ChatGroq

# Get API key
try:
    GROQ_API_KEY = userdata.get('GROQ_API_KEY')
    print(" API Key loaded!")
except:
    GROQ_API_KEY = "your_groq_api_key_here"  # Paste here if needed
    print(" Using hardcoded key")

os.environ["GROQ_API_KEY"] = GROQ_API_KEY

# Setup faker
fake = Faker()
Faker.seed(42)
random.seed(42)

print(" Setup complete!")



# STEP 3: GENERATE SIMPLE DATA (10 vendors, 20 invoices, 30 products)


print("\n Generating data...")

# Generate 10 vendors
vendors_data = []
categories = ["Electronics", "Office Supplies", "Furniture", "IT Equipment", "Packaging"]

for i in range(10):
    vendors_data.append({
        "id": f"V{i+1}",
        "name": fake.company(),
        "category": random.choice(categories),
        "rating": round(random.uniform(3.5, 5.0), 1)
    })

# Generate 20 invoices
invoices_data = []
for i in range(20):
    invoices_data.append({
        "id": f"INV{i+1:03d}",
        "vendor_id": random.choice([v["id"] for v in vendors_data]),
        "amount": round(random.uniform(1000, 20000), 2),
        "status": random.choice(["Paid", "Paid", "Unpaid", "Overdue"])  # More paid than unpaid
    })

# Generate 30 products
products_data = []
product_names = ["Laptop", "Monitor", "Desk", "Chair", "Printer", "Keyboard", "Mouse"]

for i in range(30):
    products_data.append({
        "id": f"P{i+1:03d}",
        "name": random.choice(product_names),
        "vendor_id": random.choice([v["id"] for v in vendors_data]),
        "status": random.choice(["Delivered", "In Transit", "In Transit", "Delayed"])
    })

print(f" Generated {len(vendors_data)} vendors, {len(invoices_data)} invoices, {len(products_data)} products")

# Show samples
print("\n Sample Vendor:", vendors_data[0])
print(" Sample Invoice:", invoices_data[0])
print(" Sample Product:", products_data[0])


# STEP 4: SETUP QDRANT (SIMPLE VERSION)


print("\n Setting up Qdrant...")

# Start Qdrant
qdrant = QdrantClient(":memory:")

# Load lightweight embedding model
print(" Loading embedding model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
vector_size = 384  # This model uses 384 dimensions

print(f" Qdrant ready! Vector size: {vector_size}")



# STEP 5: CREATE COLLECTIONS & UPLOAD DATA


print("\n Creating collections...")

# Create vendors collection
qdrant.create_collection(
    collection_name="vendors",
    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
)

# Create invoices collection
qdrant.create_collection(
    collection_name="invoices",
    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
)

# Create products collection
qdrant.create_collection(
    collection_name="products",
    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
)

print(" Collections created!")

# Upload vendors
print("\n Uploading vendors...")
vendor_points = []
for idx, v in enumerate(vendors_data):
    text = f"{v['name']} sells {v['category']} with {v['rating']} star rating"
    vector = embedder.encode(text).tolist()
    vendor_points.append(PointStruct(id=idx, vector=vector, payload=v))

qdrant.upsert(collection_name="vendors", points=vendor_points)
print(f" Uploaded {len(vendor_points)} vendors")

# Upload invoices
print(" Uploading invoices...")
invoice_points = []
for idx, inv in enumerate(invoices_data):
    text = f"Invoice {inv['id']} for vendor {inv['vendor_id']} amount ${inv['amount']} status {inv['status']}"
    vector = embedder.encode(text).tolist()
    invoice_points.append(PointStruct(id=idx, vector=vector, payload=inv))

qdrant.upsert(collection_name="invoices", points=invoice_points)
print(f" Uploaded {len(invoice_points)} invoices")

# Upload products
print(" Uploading products...")
product_points = []
for idx, prod in enumerate(products_data):
    text = f"{prod['name']} from vendor {prod['vendor_id']} status {prod['status']}"
    vector = embedder.encode(text).tolist()
    product_points.append(PointStruct(id=idx, vector=vector, payload=prod))

qdrant.upsert(collection_name="products", points=product_points)
print(f"Uploaded {len(product_points)} products")



# STEP 6: CREATE SIMPLE SEARCH FUNCTIONS (UPDATED FOR MODERN QDRANT)


def search_vendors(query, limit=3):
    """Search vendors by query"""
    vec = embedder.encode(query).tolist()
    # UPDATED: Use query_points instead of search
    results = qdrant.query_points(
        collection_name="vendors",
        query=vec,  # Changed from query_vector to query
        limit=limit
    ).points  # Add .points to get the actual results

    output = []
    for r in results:
        v = r.payload
        output.append(f"• {v['name']} - {v['category']} ({v['rating']}⭐)")

    return "\n".join(output) if output else "No vendors found"

def search_invoices(query, limit=3):
    """Search invoices by query"""
    vec = embedder.encode(query).tolist()
    # UPDATED: Use query_points instead of search
    results = qdrant.query_points(
        collection_name="invoices",
        query=vec,
        limit=limit
    ).points

    output = []
    for r in results:
        inv = r.payload
        output.append(f"• {inv['id']}: ${inv['amount']:,.2f} - {inv['status']}")

    return "\n".join(output) if output else "No invoices found"

def search_products(query, limit=3):
    """Search products by query"""
    vec = embedder.encode(query).tolist()
    # UPDATED: Use query_points instead of search
    results = qdrant.query_points(
        collection_name="products",
        query=vec,
        limit=limit
    ).points

    output = []
    for r in results:
        p = r.payload
        output.append(f"• {p['name']} - {p['status']}")

    return "\n".join(output) if output else "No products found"

print("Search functions ready!")

# Quick test
print("\n Test search:")
print(search_vendors("electronics", limit=2))


# STEP 7: CREATE SIMPLE AI AGENT (NO LANGCHAIN - DIRECT APPROACH)


print("\nSetting up AI...")

# Initialize LLM with smaller model
llm = ChatGroq(
    model="llama-3.1-8b-instant",  # Using 8B model - MUCH FASTER!
    temperature=0.1,
    max_tokens=500  # Short responses
)

print("AI ready!")



# STEP 8: SIMPLE QUERY FUNCTION (LIGHTWEIGHT)


def ask_question(question):
    """
    Simple function that routes questions to the right search
    and formats the answer using AI
    """

    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print(f"{'='*60}\n")

    question_lower = question.lower()

    # Determine what to search
    search_results = ""

    if any(word in question_lower for word in ['vendor', 'supplier', 'company']):
        print("Searching vendors...")
        search_results += "VENDORS:\n" + search_vendors(question, limit=3) + "\n\n"

    if any(word in question_lower for word in ['invoice', 'bill', 'payment', 'unpaid', 'paid']):
        print("Searching invoices...")
        search_results += "INVOICES:\n" + search_invoices(question, limit=3) + "\n\n"

    if any(word in question_lower for word in ['product', 'item', 'delivery', 'transit', 'shipped']):
        print("Searching products...")
        search_results += "PRODUCTS:\n" + search_products(question, limit=3) + "\n\n"

    # If no keywords matched, search vendors by default
    if not search_results:
        print("Searching vendors...")
        search_results = "VENDORS:\n" + search_vendors(question, limit=3)

    # Use AI to format a nice response
    prompt = f"""Based on this search data, answer the user's question clearly and concisely.

User Question: {question}

Search Results:
{search_results}

Provide a brief, helpful answer (2-3 sentences max):"""

    print("\nAI is thinking...\n")

    response = llm.invoke(prompt)
    answer = response.content

    print(" ANSWER:")
    print(answer)
    print("\n" + "="*60)

    return answer

print("\nSystem ready!")
print("\nTry: ask_question('Find electronics vendors')")



# STEP 9: RUN DEMO QUERIES


print("\n" + "#"*60)
print("# DEMO 1: Find Electronics Vendors")
print("#"*60)
ask_question("Show me vendors that sell electronics")

print("\n" + "#"*60)
print("# DEMO 2: Find Unpaid Invoices")
print("#"*60)
ask_question("What unpaid invoices do we have?")

print("\n" + "#"*60)
print("# DEMO 3: Track Products")
print("#"*60)
ask_question("What products are in transit?")

print("\n" + "#"*60)
print("# DEMO 4: Vendor Ratings")
print("#"*60)
ask_question("Show me highly rated vendors")



# STEP 10: STATISTICS


print("\n" + "="*60)
print(" SYSTEM STATISTICS")
print("="*60)

vendors_df = pd.DataFrame(vendors_data)
invoices_df = pd.DataFrame(invoices_data)
products_df = pd.DataFrame(products_data)

print(f"\nTotal Vendors: {len(vendors_df)}")
print(f"Total Invoices: {len(invoices_df)}")
print(f"Total Products: {len(products_df)}")

print(f"\nVendor Categories: {', '.join(vendors_df['category'].unique())}")
print(f"Unpaid Invoices: {len(invoices_df[invoices_df['status'] != 'Paid'])}")
print(f"Products In Transit: {len(products_df[products_df['status'] == 'In Transit'])}")

print("\n" + "="*60)
print("DEMO COMPLETE!")
print("="*60)

print("""
 Key Features Demonstrated:

1. Vector Search - Understands meaning, not just keywords
2. Multiple Data Collections - Vendors, Invoices, Products
3. Semantic Similarity - Finds related items
4. AI-Powered Responses - Natural language answers
5. Fast Performance - Runs on 8B model

 Try Your Own Questions:
   ask_question("Find furniture suppliers")
   ask_question("Show expensive invoices")
   ask_question("What items are delayed?")
""")



print("\n" + "="*60)
print("BONUS: Vector Similarity Demo")
print("="*60)

print("\nHow similar are these search terms?\n")

terms = ["electronics", "IT equipment", "furniture", "office supplies"]

for term in terms:
    print(f"\nSearching for: '{term}'")
    results = search_vendors(term, limit=2)
    print(results)

print("\n Notice how:")
print("   - 'electronics' finds tech vendors")
print("   - 'IT equipment' finds similar tech vendors")
print("   - 'furniture' finds furniture vendors")
print("   - Vector search understands meaning!")
