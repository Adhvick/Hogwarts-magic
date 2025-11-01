# hogwarts_app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

# Magical page setup
st.set_page_config(page_title="Hogwarts Mood Magic", page_icon="⚡", layout="wide")

# Title with magic
st.title("⚡ Hogwarts Character Mood Magic")
st.markdown("### Discover the emotions of your favorite wizards! 🪄")

# Load data with encoding fix
@st.cache_data
def load_data():
    try:
        characters = pd.read_csv(
            'Characters.csv',
            encoding='latin-1',
            on_bad_lines='skip',
            engine="python"
        )
        dialogue = pd.read_csv(
            'Dialogue.csv',
            encoding='latin-1',
            on_bad_lines='skip',
            engine="python"
        )
        places = pd.read_csv(
            'Places.csv',
            encoding='latin-1',
            on_bad_lines='skip',
            engine="python"
        )
        spells = pd.read_csv(
            'Spells.csv',
            encoding='latin-1',
            on_bad_lines='skip',
            engine="python"
        )

        # ✅ Remove invisible or corrupt characters
        def clean_text(df):
            return df.applymap(
                lambda x: x.encode('ascii', 'ignore').decode('ascii')
                if isinstance(x, str) else x
            )

        characters = clean_text(characters)
        dialogue = clean_text(dialogue)
        places = clean_text(places)
        spells = clean_text(spells)

        st.success("✅ Data Loaded + Cleaned Successfully!")
        return characters, dialogue, places, spells

    except Exception as e:
        st.error(f"❌ Loading Failed: {e}")
        return None, None, None, None

characters, dialogue, places, spells = load_data()

# Initialize sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# Sidebar for navigation
st.sidebar.title("🔮 Magical Navigation")
st.sidebar.markdown("---")
page = st.sidebar.radio("Choose Your Magic:", 
                       ["🏰 Home", 
                        "😊 Character Moods", 
                        "🏠 House Analysis", 
                        "✨ Spell Explorer",
                        "🗺️ Places Map"])

# Home Page
if page == "🏰 Home":
    st.header("🏰 Welcome to Hogwarts Data Magic!")
    
    if characters is not None:
        # Stats in columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("🧙 Total Characters", len(characters))
        with col2:
            st.metric("💬 Total Dialogues", len(dialogue))
        with col3:
            st.metric("🏠 Hogwarts Houses", characters['House'].nunique())
        with col4:
            st.metric("✨ Magical Spells", len(spells))
        
        st.markdown("---")
        
        # Character preview
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎭 Our Magical Characters")
            st.dataframe(characters[['Character Name', 'House', 'Species']].head(8))
        
        with col2:
            st.subheader("🏠 House Distribution")
            house_counts = characters['House'].value_counts()
            fig, ax = plt.subplots()
            colors = ['#AE0001', '#2A623D', '#FFDB00', '#222F5B', '#740001']
            ax.pie(house_counts.values, labels=house_counts.index, autopct='%1.1f%%', 
                  colors=colors[:len(house_counts)])
            ax.set_title('Hogwarts Houses')
            st.pyplot(fig)
    
    else:
        st.error("❌ Could not load data. Please check your CSV files.")

# Character Moods Page
elif page == "😊 Character Moods":
    st.header("😊 Character Mood Analysis")
    
    if characters is not None and dialogue is not None:
        # Select a character
        col1, col2 = st.columns([1, 2])
        
        with col1:
            selected_character = st.selectbox("Choose a Wizard:", characters['Character Name'].unique())
        
        if selected_character:
            # Get character data
            char_data = characters[characters['Character Name'] == selected_character].iloc[0]
            char_id = char_data['Character ID']
            
            # Get character's dialogues
            char_dialogues = dialogue[dialogue['Character ID'] == char_id]
            
            with col2:
                st.subheader(f"🔮 {selected_character}'s Magical Profile")
                
                # Character info in columns
                info_col1, info_col2 = st.columns(2)
                
                with info_col1:
                    st.write(f"*House:* 🏠 {char_data['House']}")
                    st.write(f"*Species:* 🧬 {char_data['Species']}")
                    st.write(f"*Gender:* 👤 {char_data['Gender']}")
                
                with info_col2:
                    st.metric("Number of Dialogues", len(char_dialogues))
                    if pd.notna(char_data['Patronus']):
                        st.write(f"*Patronus:* ⚡ {char_data['Patronus']}")
            
            # Analyze sentiment if character has dialogues
            if len(char_dialogues) > 0:
                st.markdown("---")
                st.subheader("📊 Mood Magic Analysis")
                
                # Analyze sentiments
                sentiments = []
                for dialog in char_dialogues['Dialogue'].head(30):  # Analyze first 30
                    sentiment = analyzer.polarity_scores(str(dialog))
                    sentiments.append(sentiment['compound'])
                
                avg_sentiment = np.mean(sentiments)
                
                # Display mood with emojis
                mood_col1, mood_col2, mood_col3 = st.columns(3)
                
                with mood_col1:
                    if avg_sentiment > 0.1:
                        st.success(f"*Overall Mood:* 😊 HAPPY")
                        st.balloons()
                    elif avg_sentiment < -0.1:
                        st.error(f"*Overall Mood:* 😠 ANGRY")
                    else:
                        st.info(f"*Overall Mood:* 😐 NEUTRAL")
                
                with mood_col2:
                    st.metric("Sentiment Score", f"{avg_sentiment:.3f}")
                
                with mood_col3:
                    positivity = len([s for s in sentiments if s > 0.1])
                    st.metric("Positive Dialogues", f"{positivity}/{len(sentiments)}")
                
                # Sentiment distribution chart
                fig, ax = plt.subplots()
                ax.hist(sentiments, bins=10, color='purple', alpha=0.7, edgecolor='black')
                ax.set_xlabel('Sentiment Score (-1 to +1)')
                ax.set_ylabel('Number of Dialogues')
                ax.set_title(f'{selected_character} Sentiment Distribution')
                ax.axvline(avg_sentiment, color='red', linestyle='--', label=f'Average: {avg_sentiment:.2f}')
                ax.legend()
                st.pyplot(fig)
                
                # Sample dialogues with sentiments
                st.subheader("💬 Recent Magical Words")
                for i, dialog in enumerate(char_dialogues['Dialogue'].head(5)):
                    sentiment = analyzer.polarity_scores(str(dialog))
                    if sentiment['compound'] > 0.1:
                        emoji = "😊"
                        color = "green"
                    elif sentiment['compound'] < -0.1:
                        emoji = "😠"
                        color = "red"
                    else:
                        emoji = "😐"
                        color = "blue"
                    
                    st.markdown(f"{emoji} *{dialog}*")
                    st.caption(f"Sentiment: {sentiment['compound']:.2f}")
                    st.markdown("---")
            
            else:
                st.warning(f"🤫 {selected_character} doesn't have any dialogues in the dataset.")
    
    else:
        st.error("❌ Data not loaded properly.")

# House Analysis Page
elif page == "🏠 House Analysis":
    st.header("🏠 House Mood Comparison")
    
    if characters is not None and dialogue is not None:
        st.info("🔍 Analyzing the emotional vibes of each Hogwarts house...")
        
        # Analyze each house
        house_data = []
        
        for house in characters['House'].unique():
            if pd.isna(house):
                continue
                
            house_chars = characters[characters['House'] == house]
            house_sentiments = []
            total_dialogues = 0
            
            for char_id in house_chars['Character ID']:
                char_dialogues = dialogue[dialogue['Character ID'] == char_id]
                if len(char_dialogues) > 0:
                    # Analyze first 5 dialogues for each character
                    for dialog in char_dialogues['Dialogue'].head(5):
                        sentiment = analyzer.polarity_scores(str(dialog))
                        house_sentiments.append(sentiment['compound'])
                    total_dialogues += len(char_dialogues)
            
            if house_sentiments:
                avg_sentiment = np.mean(house_sentiments)
                house_data.append({
                    'House': house,
                    'Avg_Sentiment': avg_sentiment,
                    'Total_Chars': len(house_chars),
                    'Total_Dialogues': total_dialogues
                })
        
        # Display house moods
        for house_info in house_data:
            house = house_info['House']
            mood = house_info['Avg_Sentiment']
            
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                if mood > 0.1:
                    st.success(f"🏠 *{house}*: 😊 Happy House")
                elif mood < -0.1:
                    st.error(f"🏠 *{house}*: 😠 Serious House")
                else:
                    st.info(f"🏠 *{house}*: 😐 Balanced House")
            
            with col2:
                st.write(f"Score: {mood:.3f}")
            
            with col3:
                st.write(f"Characters: {house_info['Total_Chars']}")
        
        # House comparison chart
        if house_data:
            st.markdown("---")
            st.subheader("🏆 House Mood Comparison")
            
            houses = [data['House'] for data in house_data]
            sentiments = [data['Avg_Sentiment'] for data in house_data]
            
            fig, ax = plt.subplots()
            colors = ['green' if s > 0.1 else 'red' if s < -0.1 else 'blue' for s in sentiments]
            bars = ax.bar(houses, sentiments, color=colors, alpha=0.7)
            ax.set_ylabel('Average Sentiment Score')
            ax.set_title('House Mood Comparison')
            ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            
            # Add value labels on bars
            for bar, sentiment in zip(bars, sentiments):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                       f'{sentiment:.2f}', ha='center', va='bottom')
            
            st.pyplot(fig)

# Spell Explorer Page
elif page == "✨ Spell Explorer":
    st.header("✨ Magical Spell Explorer")
    
    if spells is not None:
        # Spell search
        spell_search = st.text_input("🔍 Search for a spell by name or incantation:")
        
        if spell_search:
            filtered_spells = spells[
                spells['Spell Name'].str.contains(spell_search, case=False, na=False) | 
                spells['Incantation'].str.contains(spell_search, case=False, na=False)
            ]
        else:
            filtered_spells = spells.head(10)  # Show first 10 spells
        
        # Display spells
        for _, spell in filtered_spells.iterrows():
            with st.expander(f"*{spell['Spell Name']}* - {spell['Incantation']}"):
                st.write(f"*Effect:* {spell['Effect']}")
                if pd.notna(spell['Light']):
                    st.write(f"*Light:* {spell['Light']}")
                
                # Analyze spell effect sentiment
                effect_sentiment = analyzer.polarity_scores(str(spell['Effect']))
                sentiment_score = effect_sentiment['compound']
                
                if sentiment_score > 0.1:
                    st.write("*Magical Vibe:* 😊 Positive/Helpful")
                elif sentiment_score < -0.1:
                    st.write("*Magical Vibe:* 😠 Dangerous/Dark")
                else:
                    st.write("*Magical Vibe:* 😐 Neutral/Utility")
        
        # Spell statistics
        st.markdown("---")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Spell Statistics")
            st.write(f"Total Spells: {len(spells)}")
            
            if len(spells) > 0:
                # Analyze spell sentiments
                spell_sentiments = []
                for _, spell in spells.iterrows():
                    sentiment = analyzer.polarity_scores(str(spell['Effect']))
                    spell_sentiments.append(sentiment['compound'])
                
                avg_spell_sentiment = np.mean(spell_sentiments)
                st.write(f"Average Spell Sentiment: {avg_spell_sentiment:.3f}")
        
        with col2:
            st.subheader("🔮 Quick Spell Facts")
            if len(spells) > 0:
                longest_spell = spells.loc[spells['Spell Name'].str.len().idxmax()]
                st.write(f"Longest spell name: *{longest_spell['Spell Name']}*")

# Places Map Page
elif page == "🗺️ Places Map":
    st.header("🗺️ Magical Places Explorer")
    
    if places is not None and dialogue is not None:
        st.info("🌍 Exploring the magical locations of the wizarding world...")
        
        # Most mentioned places
        place_mentions = dialogue['Place ID'].value_counts().head(10)
        
        st.subheader("🏆 Most Popular Magical Locations")
        
        for place_id, count in place_mentions.items():
            place_name = places[places['Place ID'] == place_id]['Place Name']
            if len(place_name) > 0:
                place_name = place_name.iloc[0]
                st.write(f"*{place_name}*: {count} dialogues")
        
        # Place categories
        if 'Place Category' in places.columns:
            st.markdown("---")
            st.subheader("📂 Location Categories")
            
            category_counts = places['Place Category'].value_counts()
            fig, ax = plt.subplots()
            ax.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%')
            ax.set_title('Magical Place Categories')
            st.pyplot(fig)

# Footer
st.markdown("---")
st.caption("Made with magic 🪄 and machine learning | Hogwarts Data Chronicles")

# Add some magical style
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #740001;
    }
    .magic-text {
        background: linear-gradient(45deg, #740001, #2A623D, #FFDB00, #222F5B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)