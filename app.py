import os
import sys
import pickle
import streamlit as st
import numpy as np


class Recommendation:
    def __init__(self):
        self.book_pivot_path = os.path.join('artifacts', 'book_pivot.pkl')
        self.final_rating_path = os.path.join('artifacts', 'final_rating.pkl')
        self.model_path = os.path.join('artifacts', 'model.pkl')

    def fetch_poster(self, suggestion):
        try:
            book_name = []
            ids_index = []
            poster_url = []
            book_pivot = pickle.load(open(self.book_pivot_path, 'rb'))
            final_rating = pickle.load(open(self.final_rating_path, 'rb'))

            for book_id in suggestion:
                book_name.append(book_pivot.index[book_id])

            for name in book_name[0]: 
                ids = np.where(final_rating['title'] == name)[0][0]
                ids_index.append(ids)

            for idx in ids_index:
                url = final_rating.iloc[idx]['img_url']
                poster_url.append(url)

            return poster_url
        
        except Exception as e:
            raise Exception(e) from e


    def recommend_book(self, book_name):
        try:
            books_list = []
            model = pickle.load(open(self.model_path, 'rb'))
            book_pivot = pickle.load(open(self.book_pivot_path, 'rb'))
            book_id = np.where(book_pivot.index == book_name)[0][0]
            distance, suggestion = model.kneighbors(book_pivot.iloc[book_id, :].values.reshape(1, -1), n_neighbors=6)

            poster_url = self.fetch_poster(suggestion)
            
            for i in range(len(suggestion)):
                books = book_pivot.index[suggestion[i]]
                for j in books:
                    books_list.append(j)
            return books_list, poster_url   
        
        except Exception as e:
            raise Exception(e) from e

    def train_engine(self):
        st.warning("Training Pipeline is not available in the standalone version.")

    def recommendations_engine(self, selected_books):
        try:
            recommended_books, poster_url = self.recommend_book(selected_books)
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.text(recommended_books[1])
                st.image(poster_url[1])
            with col2:
                st.text(recommended_books[2])
                st.image(poster_url[2])

            with col3:
                st.text(recommended_books[3])
                st.image(poster_url[3])
            with col4:
                st.text(recommended_books[4])
                st.image(poster_url[4])
            with col5:
                st.text(recommended_books[5])
                st.image(poster_url[5])
        except Exception as e:
            raise Exception(e) from e
        
if __name__ == "__main__":
    st.header('End to End Books Recommender System')
    st.text("This is a collaborative filtering based recommendation system!")

    obj = Recommendation()

    # Training
    if st.button('Train Recommender System'):
        obj.train_engine()

    book_names_path = os.path.join('artifacts', 'book_names.pkl')
    book_names = pickle.load(open(book_names_path, 'rb'))
    selected_books = st.selectbox(
        "Type or select a book from the dropdown",
        book_names)
    
    # Recommendation
    if st.button('Show Recommendation'):
        obj.recommendations_engine(selected_books)