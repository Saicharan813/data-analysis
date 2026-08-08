import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent
DATA_PATH = WORKSPACE_DIR / "dataset.csv"
OUTPUT_DIR = WORKSPACE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

results = []


def add_result(*lines):
    for line in lines:
        results.append(str(line))


def save_plot(name):
    plt.tight_layout()
    path = OUTPUT_DIR / f"{name}.png"
    plt.savefig(path, dpi=300)
    add_result(f"Saved plot: {path.name}")
    plt.close()


def print_section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    add_result("")
    add_result("=" * 60)
    add_result(title)
    add_result("=" * 60)


# Load data
print_section("COGNIFYZ DATA ANALYSIS")
df = pd.read_csv(DATA_PATH)

add_result(f"Dataset Shape: {df.shape}")
print("Dataset Shape:")
print(df.shape)

add_result("\nFirst 5 Rows:")
print("\nFirst 5 Rows:")
print(df.head())
add_result(df.head().to_string())

add_result("\nMissing Values:")
print("\nMissing Values:")
print(df.isnull().sum())
add_result(df.isnull().sum().to_string())


# LEVEL 1 - TASK 1: TOP CUISINES
print_section("LEVEL 1 - TASK 1: TOP CUISINES")
cuisine_data = df['Cuisines'].dropna().str.split(', ')
all_cuisines = cuisine_data.explode()

top_cuisines = all_cuisines.value_counts().head(3)

add_result("\nTop 3 Cuisines:")
print("\nTop 3 Cuisines:")
print(top_cuisines)
add_result(top_cuisines.to_string())

cuisine_percentage = (top_cuisines / len(df)) * 100
add_result("\nPercentage:")
print("\nPercentage:")
print(cuisine_percentage)
add_result(cuisine_percentage.to_string())

plt.figure(figsize=(8, 5))
top_cuisines.plot(kind='bar', color='steelblue')
plt.title('Top 3 Most Common Cuisines')
plt.xlabel('Cuisine')
plt.ylabel('Number of Restaurants')
plt.xticks(rotation=0)
save_plot('top_cuisines')


# LEVEL 1 - TASK 2: CITY ANALYSIS
print_section("LEVEL 1 - TASK 2: CITY ANALYSIS")
city_counts = df['City'].value_counts()

add_result("\nTop 10 Cities:")
print("\nTop 10 Cities:")
print(city_counts.head(10))
add_result(city_counts.head(10).to_string())

add_result("\nCity with Most Restaurants:")
print("\nCity with Most Restaurants:")
print(city_counts.idxmax())
print("Number:", city_counts.max())
add_result(f"{city_counts.idxmax()} ({city_counts.max()})")

city_rating = df.groupby('City')['Aggregate rating'].mean().sort_values(ascending=False)

add_result("\nTop 10 Cities by Average Rating:")
print("\nTop 10 Cities by Average Rating:")
print(city_rating.head(10))
add_result(city_rating.head(10).to_string())

highest_rating_city = city_rating.idxmax()
highest_rating = city_rating.max()

add_result("\nHighest Average Rating City:")
print("\nHighest Average Rating City:")
print(highest_rating_city)
print("Average Rating:", round(highest_rating, 2))
add_result(f"{highest_rating_city} ({round(highest_rating, 2)})")

plt.figure(figsize=(10, 6))
city_counts.head(10).plot(kind='bar', color='mediumpurple')
plt.title('Top 10 Cities by Number of Restaurants')
plt.xlabel('City')
plt.ylabel('Number of Restaurants')
plt.xticks(rotation=45)
save_plot('city_counts')


# LEVEL 1 - TASK 3: PRICE RANGE DISTRIBUTION
print_section("LEVEL 1 - TASK 3: PRICE RANGE DISTRIBUTION")
price_counts = df['Price range'].value_counts().sort_index()
price_percentage = (price_counts / len(df)) * 100

add_result("\nPrice Range Counts:")
print("\nPrice Range Counts:")
print(price_counts)
add_result(price_counts.to_string())

add_result("\nPrice Range Percentage:")
print("\nPrice Range Percentage:")
print(price_percentage)
add_result(price_percentage.to_string())

plt.figure(figsize=(8, 5))
price_counts.plot(kind='bar', color='darkorange')
plt.title('Distribution of Restaurant Price Ranges')
plt.xlabel('Price Range')
plt.ylabel('Number of Restaurants')
plt.xticks(rotation=0)
save_plot('price_range_distribution')


# LEVEL 1 - TASK 4: ONLINE DELIVERY
print_section("LEVEL 1 - TASK 4: ONLINE DELIVERY")
delivery_counts = df['Has Online delivery'].value_counts()
delivery_percentage = (delivery_counts / len(df)) * 100

add_result("\nOnline Delivery Count:")
print("\nOnline Delivery Count:")
print(delivery_counts)
add_result(delivery_counts.to_string())

add_result("\nOnline Delivery Percentage:")
print("\nOnline Delivery Percentage:")
print(delivery_percentage)
add_result(delivery_percentage.to_string())

delivery_rating = df.groupby('Has Online delivery')['Aggregate rating'].mean()

add_result("\nAverage Rating:")
print("\nAverage Rating:")
print(delivery_rating)
add_result(delivery_rating.to_string())

plt.figure(figsize=(7, 5))
delivery_rating.plot(kind='bar', color='seagreen')
plt.title('Average Rating: Online Delivery vs No Online Delivery')
plt.xlabel('Online Delivery')
plt.ylabel('Average Rating')
plt.xticks(rotation=0)
save_plot('online_delivery_rating')


# LEVEL 2 - TASK 1: RESTAURANT RATINGS
print_section("LEVEL 2 - TASK 1: RESTAURANT RATINGS")
rating_counts = df['Aggregate rating'].value_counts().sort_index()

add_result("\nRating Distribution:")
print("\nRating Distribution:")
print(rating_counts)
add_result(rating_counts.to_string())

most_common_rating = df['Aggregate rating'].mode()[0]
add_result("\nMost Common Rating:")
print("\nMost Common Rating:")
print(most_common_rating)
add_result(str(most_common_rating))

average_votes = df['Votes'].mean()
add_result("\nAverage Number of Votes:")
print("\nAverage Number of Votes:")
print(round(average_votes, 2))
add_result(str(round(average_votes, 2)))

plt.figure(figsize=(10, 6))
rating_counts.plot(kind='bar', color='tomato')
plt.title('Distribution of Restaurant Ratings')
plt.xlabel('Aggregate Rating')
plt.ylabel('Number of Restaurants')
save_plot('rating_distribution')


# LEVEL 2 - TASK 2: CUISINE COMBINATION
print_section("LEVEL 2 - TASK 2: CUISINE COMBINATION")
cuisine_combinations = df['Cuisines'].dropna().value_counts()

add_result("\nTop 10 Cuisine Combinations:")
print("\nTop 10 Cuisine Combinations:")
print(cuisine_combinations.head(10))
add_result(cuisine_combinations.head(10).to_string())

cuisine_rating = df.groupby('Cuisines')['Aggregate rating'].agg(['count', 'mean'])
popular_cuisines = cuisine_rating[cuisine_rating['count'] >= 10]
highest_rated_combinations = popular_cuisines.sort_values(by='mean', ascending=False).head(10)

add_result("\nHighest Rated Popular Cuisine Combinations:")
print("\nHighest Rated Popular Cuisine Combinations:")
print(highest_rated_combinations)
add_result(highest_rated_combinations.to_string())

plt.figure(figsize=(10, 6))
highest_rated_combinations['mean'].sort_values().plot(kind='barh', color='cadetblue')
plt.title('Highest Rated Popular Cuisine Combinations')
plt.xlabel('Average Rating')
plt.ylabel('Cuisine Combination')
save_plot('cuisine_combinations')


# LEVEL 2 - TASK 3: GEOGRAPHIC ANALYSIS
print_section("LEVEL 2 - TASK 3: GEOGRAPHIC ANALYSIS")
add_result("\nLatitude/Longitude Sample:")
print("\nLatitude/Longitude Sample:")
print(df[['Latitude', 'Longitude']].head())
add_result(df[['Latitude', 'Longitude']].head().to_string())

# Group nearby coordinates into 0.1-degree cells to make dense geographic
# clusters explicit in the text report as well as on the scatter plot.
geo_data = df[['Latitude', 'Longitude']].dropna().copy()
geo_data = geo_data[(geo_data['Latitude'] != 0) & (geo_data['Longitude'] != 0)]
geo_data['Latitude cell'] = geo_data['Latitude'].round(1)
geo_data['Longitude cell'] = geo_data['Longitude'].round(1)
geo_clusters = (
    geo_data.groupby(['Latitude cell', 'Longitude cell'])
    .size()
    .sort_values(ascending=False)
    .head(10)
)

add_result("\nDensest Geographic Clusters (0.1-degree coordinate cells):")
print("\nDensest Geographic Clusters (0.1-degree coordinate cells):")
print(geo_clusters)
add_result(geo_clusters.to_string())

plt.figure(figsize=(12, 8))
scatter = plt.scatter(geo_data['Longitude'], geo_data['Latitude'],
                      c=df.loc[geo_data.index, 'Aggregate rating'], alpha=0.5)
plt.colorbar(scatter, label='Aggregate Rating')
plt.title('Geographic Distribution of Restaurants')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
save_plot('geographic_distribution')


# LEVEL 2 - TASK 4: RESTAURANT CHAINS
print_section("LEVEL 2 - TASK 4: RESTAURANT CHAINS")
restaurant_counts = df['Restaurant Name'].value_counts()
chains = restaurant_counts[restaurant_counts > 1]

add_result("\nRestaurant Chains:")
print("\nRestaurant Chains:")
print(chains.head(20))
add_result(chains.head(20).to_string())

top_chains = restaurant_counts.head(10)
add_result("\nTop 10 Restaurant Chains:")
print("\nTop 10 Restaurant Chains:")
print(top_chains)
add_result(top_chains.to_string())

chain_rating = df.groupby('Restaurant Name')['Aggregate rating'].mean()
top_chain_rating = chain_rating.loc[top_chains.index].sort_values(ascending=False)

add_result("\nAverage Rating of Top Restaurant Chains:")
print("\nAverage Rating of Top Restaurant Chains:")
print(top_chain_rating)
add_result(top_chain_rating.to_string())

plt.figure(figsize=(10, 6))
top_chains.sort_values().plot(kind='barh', color='slateblue')
plt.title('Top 10 Restaurant Chains')
plt.xlabel('Number of Restaurants')
plt.ylabel('Restaurant Chain')
save_plot('restaurant_chains')


# Save text report
report_path = OUTPUT_DIR / 'analysis_report.txt'
report_path.write_text("\n".join(results), encoding='utf-8')
print(f"\nSaved analysis report: {report_path}")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 60)
