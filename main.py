import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE  
from sklearn.preprocessing import StandardScaler
from pinecone.grpc import PineconeGRPC as Pinecone
from pinecone import ServerlessSpec
from core.config import PINECONE_API_KEY 

# --- SETTINGS ---
INDEX_NAME = "ali"
EMBED_MODEL = "multilingual-e5-large"
pc = Pinecone(api_key=PINECONE_API_KEY)

def get_index():
    if INDEX_NAME not in [idx.name for idx in pc.list_indexes()]:
        pc.create_index(name=INDEX_NAME, dimension=1024, metric="cosine", 
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    return pc.Index(INDEX_NAME)

def visualize_professional(doc_vectors, doc_metas, query_vector, query_text):
    """
    Expert-level visualization using T-SNE for better neighborhood preservation.
    """
    print("\nSTAGE 3: Computing Semantic Landscape...")
    
    # 1. Prepare Data
    all_vectors = np.vstack([doc_vectors, query_vector])
    
    # 2. Dimensionality Reduction (t-SNE)
    tsne = TSNE(n_components=2, perplexity=min(5, len(doc_vectors)), init='pca', random_state=42)
    coords = tsne.fit_transform(all_vectors)
    
    doc_coords = coords[:-1]
    query_coords = coords[-1]

    # 3. Plotting Setup
    plt.style.use('seaborn-v0_8-muted') 
    fig, ax = plt.subplots(figsize=(14, 9))
    
    colors = {'Tech': '#1f77b4', 'Food': '#ff7f0e', 'Science': '#2ca02c'}
    
    # 4. Plot Documents
    for i, meta in enumerate(doc_metas):
        color = colors.get(meta['category'], '#7f7f7f')
        ax.scatter(doc_coords[i, 0], doc_coords[i, 1], c=color, s=400, 
                   edgecolors='white', linewidth=1.5, alpha=0.85, label=meta['category'])
        
        ax.annotate(meta['id'], (doc_coords[i, 0], doc_coords[i, 1]), 
                    xytext=(0, 12), textcoords='offset points', ha='center', 
                    fontsize=9, fontweight='bold', alpha=0.7)

    # 5. Plot Query
    ax.scatter(query_coords[0], query_coords[1], c='red', s=900, marker='*', 
               edgecolors='black', linewidth=1, zorder=15, label='Search Query')
    
    ax.annotate(f"QUERY: {query_text}", (query_coords[0], query_coords[1]),
                xytext=(0, -25), textcoords='offset points', ha='center',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", alpha=0.2),
                fontsize=11, fontweight='black', color='red')

    # 6. Draw 'Retrieval' Connection line to the closest match
    distances = np.linalg.norm(doc_coords - query_coords, axis=1)
    closest_idx = np.argmin(distances)
    ax.plot([query_coords[0], doc_coords[closest_idx, 0]], 
            [query_coords[1], doc_coords[closest_idx, 1]], 
            color='red', linestyle='--', alpha=0.4, zorder=1)

    # 7. Legend & Clean up
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles)) 
    ax.legend(by_label.values(), by_label.keys(), loc='upper right', frameon=True)
    
    ax.set_title(f"Pinecone Semantic Space Visualization\nModel: {EMBED_MODEL}", loc='left', fontsize=16, fontweight='bold')
    ax.set_axis_off() 
    
    plt.tight_layout()
    plt.show()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    index = get_index()
    
    # Define our data
    demo_docs = [
        {"id": "java.txt", "cat": "Tech", "text": "passage: Advanced backend development with Java Spring Boot frameworks."},
        {"id": "python.txt", "cat": "Tech", "text": "passage: Writing clean Python code for scalable machine learning pipelines."},
        {"id": "pizza.txt", "cat": "Food", "text": "passage: Traditional neapolitan pizza recipe with fresh basil and tomatoes."},
        {"id": "burger.txt", "cat": "Food", "text": "passage: The art of making a perfect smash burger with melted cheese."},
        {"id": "mars.txt", "cat": "Science", "text": "passage: NASA's rover missions searching for microbial life on Mars."},
        {"id": "physics.txt", "cat": "Science", "text": "passage: Theoretical physics and the study of black hole singularities."}
    ]
    
    # STAGE 1: Embedding and Upserting
    print("STAGE 1: Embedding with E5 prefixes and Upserting...")
    res = pc.inference.embed(
        model=EMBED_MODEL, 
        inputs=[d["text"] for d in demo_docs], 
        parameters={"input_type": "passage"}
    )
    
    doc_vectors_list = [r.values for r in res]
    doc_metas = [{"id": d["id"], "category": d["cat"]} for d in demo_docs]
    
    index.upsert(vectors=[
        {"id": d["id"], "values": v, "metadata": {"category": d["cat"]}} 
        for d, v in zip(demo_docs, doc_vectors_list)
    ])

    # STAGE 2: Querying
    # Try: "query: fast food recipes with cheese" OR "query: quantum mechanics"
    query_text = "query: easiest programming language to learn for web development" 
    print(f"STAGE 2: Querying: '{query_text}'")
    
    query_res = pc.inference.embed(
        model=EMBED_MODEL, 
        inputs=[query_text], 
        parameters={"input_type": "query"}
    )
    query_vec = query_res[0].values

    # STAGE 3: Professional Visualization
    visualize_professional(np.array(doc_vectors_list), doc_metas, query_vec, query_text)

    # Final Output
    results = index.query(vector=query_vec, top_k=1, include_metadata=True)
    print(f"\nCLOSEST MATCH: {results['matches'][0]['id']} (Similarity Score: {results['matches'][0]['score']:.4f})")