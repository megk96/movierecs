
from . import utils


def dedupe(queries, candidates):
    '''Remove duplicate items from candidate results. Will contain no
    items from `queries`, and will be internally unique, e.g.
        `list(results)` == `set(results)`

    Assumes that `candidates` is ordered by importance, and will keep the
    first occurence of an item in `candidates`, dropping all later duplicates.

    Params
    ------
    queries : iterable
        Items used to query for candidates.
    candidates : iterable
        Results returned from a query

    Returns
    -------
    results : iterable
        Unique results across both inputs.
    '''
    # Drop query dupes
    candidates = [i for i in candidates if i not in queries]
    # Drop internal dupes
    return [i for n, i in enumerate(candidates) if i not in candidates[:n]]


def domain_test(domain_test_func, items):
    '''Split a set of item into two sets, based on whether or not it is "in-domain".

    Params
    ------
    domain_test_func : method
        Method that takes a single item as an input and returns True/False
    items : iterable
        Set of items to split

    Returns
    -------
    valid, missing : iterables

    '''
    sets = {True: [], False: []}
    for item in items:
        sets[domain_test_func(item)] += [item]

    return sets[True], sets[False]


class CollectionFilter:

    def __init__(self, movie_collection_file, movie_vote_file):
        self.m2c = json.load(open(movie_collection_file))
        self.m2v = json.load(open(movie_vote_file))
        self.c2m = utils.groupby_values(self.m2c)


    def __call__(self, seed_uris, candidate_uris):
        '''Return only the candidate URIs that are best (by vote) in their
        collection (across seeds and candidates).

        For example, the following data (ratings as comments)

        seeds = ['tmdb:movie:11',   # 82 New Hope
                 'tmdb:movie:85',   # 79 Raiders
                 'tmdb:movie:1892', # 79 Return
                ]
        cands = ['tmdb:movie:1893', # 60 Phantom
                 'tmdb:movie:1891', # 84 Empire
                 'tmdb:movie:87',   # 73 Temple
                 'tmdb:movie:217',  # 60 Kingdom
                 ]

        ..will return ['tmdb:movie:1891']. In other words, a Star Wars movie seed
        would allow a better Star Wars movie (Empire), but not the inverse.

        Params
        ------
        seed_uris : list of str
            Seed (query) items, like 'tmdb:movie:11'
        candidate_uris : list of str
            Candidate recommendations, like 'tmdb:movie:1892'

        Returns
        -------
        deduped_candidate_uris : list of str
            The subset of candidate URIs that meet the condition.
        '''
        groups = {uri: self.m2c.get(uri) for uri in seed_uris + candidate_uris}
        votes = [self.m2v.get(uri) for uri in seed_uris + candidate_uris]

        index = utils.dedupe_index_on_group(
            seed_uris + candidate_uris, votes, groups)

        # Return only the candidates, adjusting for seed list size
        return [candidate_uris[n - len(seed_uris)]
                for n in index if n >= len(seed_uris)]
