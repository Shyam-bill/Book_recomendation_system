import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Title
st.title('Book Recommendation System with Details & Images')

# Load dataset with required columns
@st.cache_data
def load_data():
    df = pd.read_csv('final_ratings.xls', usecols=[
        'User-ID', 'Book-Title', 'Book-Rating', 'Image-URL-M',
        'Book-Author', 'Year-Of-Publication', 'Publisher', 'ISBN'
    ])
    return df

# Load famous books from a text file
@st.cache_data
def load_famous_books():
    with open('famous_books.txt', 'r') as file:
        books = [line.strip() for line in file.readlines()]
    return books

df = load_data()
st.write("Data Loaded Successfully")

# Load famous books
famous_books = load_famous_books()
st.write("Famous Books Loaded Successfully")

# Filter the dataset to famous books only
filter_users = df[df['Book-Title'].isin(famous_books)]

# Pivot table: Books x Users matrix for recommendation
final_data = filter_users.pivot_table(index='Book-Title', columns='User-ID', values='Book-Rating')
final_data.fillna(0, inplace=True)

# Prepare a dictionary for image URLs
book_image_dict = filter_users.groupby('Book-Title')['Image-URL-M'].first().to_dict()

# Prepare a dataframe with unique book info for easy lookup (take first occurrence)
book_info = filter_users.drop_duplicates(subset=['Book-Title'])\
    .set_index('Book-Title')[['Book-Author', 'Year-Of-Publication', 'Publisher', 'ISBN']]

# Calculate average rating per book for display
avg_rating = filter_users.groupby('Book-Title')['Book-Rating'].mean()

# Compute similarity matrix
similarity_score = cosine_similarity(final_data)

def recommend(book_name):
    if book_name not in final_data.index:
        st.error(f"Book '{book_name}' not found.")
        return [], None

    index = np.where(final_data.index == book_name)[0][0]
    similarity_items = list(enumerate(similarity_score[index]))
    similarity_items = sorted(similarity_items, key=lambda x: x[1], reverse=True)[1:8]
    recommendations = [final_data.index[i[0]] for i in similarity_items]

    input_book_image = book_image_dict.get(book_name, None)
    return recommendations, input_book_image

def get_book_details(book_list):
    # Build a DataFrame with the required details for the given book list
    details = []
    for book in book_list:
        author = book_info.loc[book, 'Book-Author'] if book in book_info.index else 'N/A'
        year = book_info.loc[book, 'Year-Of-Publication'] if book in book_info.index else 'N/A'
        publisher = book_info.loc[book, 'Publisher'] if book in book_info.index else 'N/A'
        isbn = book_info.loc[book, 'ISBN'] if book in book_info.index else 'N/A'
        rating = round(avg_rating.get(book, 0), 2)
        details.append({
            'Book-Title': book,
            'Avg Rating': rating,
            'Author': author,
            'Year': year,
            'Publisher': publisher,
            'ISBN': isbn
        })
    return pd.DataFrame(details).set_index('Book-Title')

# User input: Dropdown for book selection
book_name = st.selectbox('Select a Book from the list:', famous_books)

if book_name:
    st.write('**You selected:**')
    st.write(book_name)

    recommendations, input_image = recommend(book_name)

    # Show input book image
    if input_image:
        st.image(input_image, width=150, caption=book_name)
    else:
        st.write("Image not available for the selected book.")

    # Show details table for input book
    st.write('**Book Details:**')
    input_details_df = get_book_details([book_name])
    st.table(input_details_df)

    if recommendations:
        st.write('**Recommended Books:**')

        # Display recommendations one by one vertically
        for rec_book in recommendations:
            rec_image = book_image_dict.get(rec_book, None)

            st.write(f"**{rec_book}**")
            if rec_image:
                st.image(rec_image, width=150)
            else:
                st.write("Image not available")

            # Display book details in a table
            rec_details_df = get_book_details([rec_book])
            st.table(rec_details_df)
            st.markdown("---")  # Divider between recommendations
