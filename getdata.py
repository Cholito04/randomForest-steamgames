import pandas as pd


def clean_data():
    # load data
    df = pd.read_csv("games.csv")

    df.columns = ['Name', 'Release date', 'Estimated owners', 'Peak CCU',
                  'Required age', 'Price', 'Discount', 'DLC count',
                  'About the game', 'Supported languages',
                  'Full audio languages', 'Reviews', 'Header image',
                  'Website', 'Support url', 'Support email', 'Windows',
                  'Mac', 'Linux', 'Metacritic score', 'Metacritic url',
                  'User score', 'Positive', 'Negative',
                  'Score rank', 'Achievements', 'Recommendations', 'Notes',
                  'Average playtime forever', 'Average playtime two weeks',
                  'Median playtime forever', 'Median playtime two weeks',
                  'Developers', 'Publishers', 'Categories',
                  'Genres', 'Tags', 'Screenshots', 'Movies']

    print(df[['Name', 'Release date']].head())

    # fill missing text fields
    df['Genres'] = df['Genres'].fillna('')
    df['Categories'] = df['Categories'].fillna('')

    # fill numeric NaNs
    df = df.fillna(0)

    # parse owners
    def parse_owners(x):
        try:
            low, high = x.replace(',', '').split(' - ')
            return (int(low) + int(high)) / 2
        except (ValueError, AttributeError):
            return 0

    # release date
    df['Release date'] = pd.to_datetime(
        df['Release date'],
        errors='coerce',
        format='mixed'
    )
    df['release_year'] = df['Release date'].dt.year
    df['release_month'] = df['Release date'].dt.month

    # handle missing dates
    df['release_year'] = df['release_year'].fillna(df['release_year'].median())
    df['release_month'] = df['release_month'].fillna(0)

    # genres
    genres = ['Action', 'Adventure', 'RPG',
              'Strategy', 'Simulation', 'Casual', 'Indie']
    for g in genres:
        df[f'genre_{g}'] = df['Genres'].str.contains(g, case=False).astype(int)

    # categories
    df['multiplayer'] = df['Categories'].str.contains('Multi',
                                                      case=False).astype(int)
    df['singleplayer'] = df['Categories'].str.contains('Single',
                                                       case=False).astype(int)

    # price buckets: free / budget / mid / premium / luxury
    df['price_free'] = (df['Price'] == 0).astype(int)
    df['price_budget'] = ((df['Price'] > 0) & (df['Price'] <= 10)).astype(int)
    df['price_mid'] = ((df['Price'] > 10) & (df['Price'] <= 30)).astype(int)
    df['price_premium'] = ((df['Price'] > 30) &
                           (df['Price'] <= 60)).astype(int)
    df['price_luxury'] = (df['Price'] > 60).astype(int)

    # keep raw price too — useful for tree splits
    df['is_free'] = df['price_free']

    # DLC count — cap outliers at 99th percentile
    dlc_cap = df['DLC count'].quantile(0.99)
    df['dlc_count'] = df['DLC count'].clip(upper=dlc_cap)

    # avg playtime — cap at 99th percentile, same reason as DLC
    playtime_cap = df['Average playtime forever'].quantile(0.99)
    df['avg_playtime'] = df['Average playtime forever'].clip(upper=playtime_cap)

    # reviews (still useful as features, just not the target anymore)
    df['total_reviews'] = df['Positive'] + df['Negative']
    df['rating'] = df['Positive'] / (df['total_reviews'] + 1)
    df['owners_mid'] = df['Estimated owners'].apply(parse_owners)

    # remove games with no meaningful data
    df = df[df['Peak CCU'] > 0]

    # target: popular if peak CCU is in the top 25%
    ccu_threshold = df['Peak CCU'].quantile(0.75)
    df['popular'] = (df['Peak CCU'] >= ccu_threshold).astype(int)

    print(f"\nCCU threshold (75th percentile): {ccu_threshold:.0f}")
    print(f"Popular games: {df['popular'].sum()} / {len(df)}")

    # features
    features = [
        'Price',
        'is_free',
        'price_budget',
        'price_mid',
        'price_premium',
        'price_luxury',
        'dlc_count',
        'avg_playtime',
        'multiplayer',
        'singleplayer',
        'release_year',
        'release_month',
        'Achievements',
    ]

    genre_features = [f'genre_{g}' for g in genres]

    final_cols = ['Name'] + features + genre_features + ['popular']

    df_clean = df[final_cols]
    return df_clean


def main():
    df_clean = clean_data()
    df_clean = df_clean.sample(n=min(121455, len(df_clean)), random_state=42)

    df_clean.to_csv("steam_cleaned.csv", index=False)

    print("Done")
    print(df_clean.head())
    print("\nClass balance:")
    print(df_clean['popular'].value_counts())


main()
