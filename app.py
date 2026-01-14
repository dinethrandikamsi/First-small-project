import streamlit as st
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

st.set_page_config(layout="wide")


df = pd.read_csv('products.csv')


def get_recom(item_id):
    temp = df.copy()
    # Gender  change into 0 1
    temp['g_val'] = temp['gender'].map({'Male': 0, 'Female': 1, 'Unisex': 0.5})
    
    # (Price, Gender, Rating)
    features = temp[['price', 'g_val', 'rating']]
    
    #  (Normalization) 
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(features)
    
    # Matrix Factorization (SVD)
    svd = TruncatedSVD(n_components=2)
    latent_matrix = svd.fit_transform(scaled_features)
    
    # (Cosine Similarity) 
    similarity = cosine_similarity(latent_matrix)
    
    idx = df[df['product_id'] == item_id].index[0]
    
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
    
    return df.iloc[[i[0] for i in sim_scores]]


if 'view_id' not in st.session_state:
    st.session_state.view_id = None

if st.session_state.view_id is None:
    st.title("🛍️ E-commerce Recommendation System")
    cols = st.columns(5)
    for i, row in df.iterrows():
        with cols[i % 5]:
            st.image(row['image_url'], use_container_width=True)
            st.markdown(f"**{row['name']}**")
            st.write(f"Rs. {row['price']}")
            if st.button("View Details", key=row['product_id']):
                st.session_state.view_id = row['product_id']
                st.rerun()
else:
    # Selected Product View
    item = df[df['product_id'] == st.session_state.view_id].iloc[0]
    if st.button("← Back"):
        st.session_state.view_id = None
        st.rerun()
        
    c1, c2 = st.columns([1, 2])
    with c1: st.image(item['image_url'], use_container_width=True)
    with c2:
        st.header(item['name'])
        st.subheader(f"Price: Rs. {item['price']}")
        st.write(f"Gender: {item['gender']} | Rating: ⭐ {item['rating']}")

    st.divider()
    st.subheader("Recommendations")
    
    # Recommendations 
    recs = get_recom(st.session_state.view_id)
    r_cols = st.columns(5)
    for i, (_, r_row) in enumerate(recs.iterrows()):
        with r_cols[i]:
            st.image(r_row['image_url'], use_container_width=True)
            st.caption(r_row['name'])
            st.write(f"**Rs. {r_row['price']}**")