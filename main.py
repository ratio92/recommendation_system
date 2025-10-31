import pandas as pd
import numpy as np
from datetime import datetime


def load_and_clean(path):
    df = pd.read_csv(path)
    df = df.dropna()

    # Usunięcie skrajnych wartości w rating (id 1 do 5)
    df = df.drop(df[(df.rating < 1) & (df.rating >= 5)].index)

    df['time'] = df['timestamp'].apply(datetime.fromtimestamp)
    return df


def top_n(df, n, tf_from, tf_to):
    # podzbioór gdzie timestamp > from < to
    if tf_from:
        df = df[df['timestamp'] >= tf_from]
    if tf_to:
        df = df[df['timestamp'] <= tf_to]
    agg = df.groupby('product_id').agg(mean_rating=('rating', 'mean'), count=('rating', 'count')).reset_index()
    return agg.head(n)


def recommend_for_user(df, user, n=10, k_sim=20):
    pivot = df.pivot_table(index='product_id', columns='user_id', values='rating')
    # compute item-item cosine similarity (on rows)
    item_mat = pivot.fillna(0).values
    # normalize rows
    norms = np.linalg.norm(item_mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    item_unit = item_mat / norms
    sim = item_unit.dot(item_unit.T)
    # map index
    idx_to_item = pivot.index.tolist()
    item_to_idx = {it: i for i, it in enumerate(idx_to_item)}
    # user's existing ratings
    user_ratings = df[df['user_id'] == user].set_index('product_id')['rating'].to_dict()
    if not user_ratings:
        # return most popular items
        pop = df.groupby('product_id').agg(mean_rating=('rating', 'mean'), count=('rating', 'count')).reset_index().sort_values(['count', 'mean_rating'], ascending=[False,False])
        return pop.head(n)['product_id'].tolist()
    # score candidate items by weighted sum of similarities * user's ratings
    scores = {}
    for item, idx in item_to_idx.items():
        if item in user_ratings:
            continue  # don't recommend already rated
        # take top-k similar items that the user rated
        sims = sim[idx]
        # find indices of items user has rated
        rated_indices = [item_to_idx[i] for i in user_ratings.keys() if i in item_to_idx]
        if not rated_indices:
            continue
        sim_vals = [(i, sims[i]) for i in rated_indices]
        sim_vals.sort(key=lambda x: x[1], reverse=True)
        topk = sim_vals[:k_sim]
        num = sum(user_ratings[idx_to_item[i]] * s for i,s in topk)
        den = sum(abs(s) for i,s in topk) + 1e-9
        scores[item] = num/den
    # fallback: if not enough scores, add popular items
    scored = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    results = [item for item,_ in scored][:n]
    if len(results) < n:
        pop = df.groupby('product_id').agg(mean_rating=('rating','mean'), count=('rating','count')).reset_index().sort_values(['count','mean_rating'], ascending=[False,False])
        for it in pop['product_id']:
            if it not in results and it not in user_ratings:
                results.append(it)
            if len(results) >= n: break
    return results[:n]


if __name__ == '__main__':
    print("Recommendation engine!")
    df = load_and_clean("ratings.csv")
    while True:
        print("Please choose:")
        print("Press 1: Top N best-rated products in given time frame e.g. last year, last month etc.")
        print("Press 2: Product recommendations for a given user")
        option = input()
        if int(option) == 1:
            print("Choose number of best-rated products:")
            n_prod = int(input())
            print("Choose time frame (from):")
            # example: 1038954848
            time_from = int(input())
            print("Choose time frame (to):")
            # example: 1047070432
            time_to = int(input())
            print("Provide number of products:")
            n_prod = int(input())
            res = top_n(df, n=n_prod, tf_from=time_from, tf_to=time_to)
            print(res)
        elif int(option) == 2:
            print("Provide userID")
            # example: 323
            user_id = input()
            rec = recommend_for_user(df, user_id)
            print(rec)
        else:
            print("Try again ...\n")

    # time_from = datetime.fromtimestamp(1038954848)
    # time_to = datetime.fromtimestamp(1047070432)
    # time_to = datetime.fromtimestamp(1047070432)