"""
Find pairs of Netflix users with Jaccard similarity > 0.5 using
MinHashing + Locality Sensitive Hashing (banding).

Usage:
    python assignment.py <seed> [path/to/user_movie_rating.npy]

Writes the pairs to result.txt as lines "u1,u2" with u1 < u2 (original 1-based user ids).
"""

import sys
import time
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.sparse import csc_matrix

# ---------------- parameters ----------------
H = 80               # signature length (number of minhash permutations)
B = 20               # number of bands
R = 4                # rows per band  (B * R <= H)
THRESHOLD = 0.5      # Jaccard similarity a pair must exceed
SIG_THRESHOLD = 0.35 # skip exact check if signatures agree on fewer than this fraction of rows
MAX_BUCKET = 10000     # buckets bigger than this are skipped (k(k-1)/2 pairs is too expensive)
OUTPUT_FILE = "result.txt"
SEED_TEST = False    # True: rerun with every seed in TEST_SEEDS (slow, for the report); False: one run with the seed given on the command line
TEST_SEEDS = range(5)


def load_data(path):
    """Load the (user, movie, rating) array and return 0-based user and movie indices."""
    data = np.load(path, mmap_mode="r")
    users = data[:, 0].astype(np.int32) - 1
    movies = data[:, 1].astype(np.int32) - 1
    return users, movies


def build_matrix(users, movies):
    """Sparse Movie x User matrix (CSC): column u holds the movies user u rated."""
    n_users, n_movies = users.max() + 1, movies.max() + 1
    ones = np.ones(len(users), dtype=np.int8)
    M = csc_matrix((ones, (movies, users)), shape=(n_movies, n_users))
    M.sort_indices() # make sure within each column, movie indices are from smallest to biggest for the loop later
    return M


def minhash(M, h, rng):
    """Signature matrix S (h x n_users): S[i, u] = first movie of user u under permutation i."""
    n_movies, n_users = M.shape
    S = np.empty((h, n_users), dtype=np.int32)

    for i in range(h):
        perm = rng.permutation(n_movies).astype(np.int32)
        movies = perm[M.indices]                                  # permuted position of every rating
        S[i] = np.minimum.reduceat(movies, M.indptr[:-1])         # min per user (column)
        # for loop was way slower here so we found reduceat function

    return S


def band_candidates(S, i, r): # LSH function
    """Hash band i of every column into buckets; return all pairs that share a bucket."""
    band = S[i*r : (i+1)*r]
    n_users = S.shape[1]

    buckets = defaultdict(list)
    for u in range(n_users):
        buckets[band[:, u].tobytes()].append(u)    # turn np object to byte so its hashable
        

    pairs = []
    for users in buckets.values():
        if 1 < len(users) <= MAX_BUCKET:
            pairs.extend(combinations(users, 2))          # (u1, u2) with u1 < u2
            # we will remove the duplicates later in main
    return pairs


def jaccard(M, u1, u2):
    """Exact Jaccard similarity of the movie sets of users u1 and u2."""
    p1 = M.indices[M.indptr[u1]:M.indptr[u1+1]]
    p2 = M.indices[M.indptr[u2]:M.indptr[u2+1]]
    inter = len(np.intersect1d(p1, p2, assume_unique=True))
    return inter / (len(p1) + len(p2) - inter)


def write_pair(u1, u2, out_file):
    """Append one pair and close the file right away (so results survive a timeout)."""
    with open(out_file, "a") as f:
        f.write(f"{u1 + 1},{u2 + 1}\n")                           # back to original 1-based ids


def run(M, seed, out_file):
    """One full MinHash + LSH run with the given seed; writes pairs to out_file and returns them."""
    seed_start = time.time()
    open(out_file, "w").close()                                   # start with an empty result file

    rng = np.random.default_rng(seed)
    S = minhash(M, H, rng)
    checked = set()
    pairs = set()

    print(f"seed {seed}: signatures ({H} x {S.shape[1]}) done in {time.time() - seed_start:.0f}s")
    for b in range(B):
        for u1, u2 in band_candidates(S, b, R):
            if (u1, u2) in checked:
                continue
            checked.add((u1, u2))

            if np.mean(S[:, u1] == S[:, u2]) < SIG_THRESHOLD:     # check if it was just chance that they were same in one bucket, if likely yes, skip full comparison
                continue
            if jaccard(M, u1, u2) > THRESHOLD:
                write_pair(u1, u2, out_file)
                pairs.add((u1, u2))

        print(f"band {b+1}/{B}: {len(checked)} candidates checked, "
              f"{len(pairs)} pairs found, {time.time() - seed_start:.0f}s")

    print(f"done: for seed {seed}, {len(pairs)} pairs written to {out_file} in {time.time() - seed_start:.0f}s")
    return pairs


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python assignment.py <seed> [data.npy]")
    seed = int(sys.argv[1])
    path = sys.argv[2] if len(sys.argv) > 2 else "user_movie_rating.npy"

    start = time.time()
    users, movies = load_data(path)
    M = build_matrix(users, movies)
    del users, movies
    print(f"matrix {M.shape} built in {time.time() - start:.0f}s") # check for report

    if not SEED_TEST:
        run(M, seed, OUTPUT_FILE)
        return

    # seed test: rerun with several seeds to show that the results are somewhat independent of randomness
    results = {s: run(M, s, f"result_seed{s}.txt") for s in TEST_SEEDS}
    union = set.union(*results.values())
    common = set.intersection(*results.values())
    print("\nseed test summary:")
    for s, pairs in results.items():
        print(f"  seed {s}: {len(pairs)} pairs")
    print(f"  found by at least one seed: {len(union)}, found by every seed: {len(common)}")

if __name__ == "__main__":
    main()