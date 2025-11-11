
import os

from . import env
from . import utils
from . import version
MAX_GROUPS_DEFAULT = 5

class BaseRecommender(object):
    """docstring for Recommender"""

    ASSET_BUCKET = env.ASSET_BUCKET
    ASSET_PATHS = {}
    CACHE_DIR = env.CACHE_PATH
    VERSION = {'movierecs': version.version}

    def __init__(self):
        super(BaseRecommender, self).__init__()
        self._assets = {}
        self._fetch_assets()
        self._domain = set()

    def _fetch_assets(self):
        self._assets = utils.fetch_assets(
            self.ASSET_PATHS,
            self.CACHE_DIR,
            self.ASSET_BUCKET,
        )

    @property
    def domain(self):
        return self._domain

    def get_recommendations(self, query_items, num_items,
                            weights=None, pool=None):
        '''Get a number of recommendations from a set of query items.

        Params
        ------
        query_items : list[str]
            Example items to query with.
        num_items : int
            Number of items to return.
        weights : list[float], default=None
            Optional set of weights to use for query items.
        pool : set
            Optional set of entities to limit results.

        Returns
        -------
        items : list[str]
            Recommended items.
        '''
        raise NotImplementedError('subclasses must implement this method')

    def pairwise_scores(self, n_items, m_items):
        '''Compute the pairwise scores between two sets of items.

        All algorithms will implement a scoring method; higher is always
        more similar (sort-descending to rank), but different algorithms
        may report scores on different ranges.

        Params
        ------
        n_items : list, len = n
            Collection of items for comparison.
        m_items : list, len = m
            Another item collection for comparison.

        Returns
        -------
        scores : list (len=n) of lists (len=m)
            Pairwise scores across items.
        '''
        raise NotImplementedError('subclasses must implement this method')

    def group_items(self, items, mode="birch", num_groups=None, max_groups = MAX_GROUPS_DEFAULT, min_items_per_group=2):
        '''Group a flat list of items into 0 or more sets.

        All algorithms will implement a grouping or clustering method.

        Params
        ------
        items : list[str], len = n
            Collection of items to be grouped
        mode : str, default="birch"
            Name of a grouping mode. Defined by each subclass's module.
        num_groups : int, default=None
            Number of groups to return. If None, algorithm(s) will pick an
            appropriate value.
        min_items_per_group : int, default=2
            Return groups containing at least this many items (inclusive)

        Returns
        -------
        groups : list[dict{items: list[str], ...}], len=num_groups
            List of groups, represented as objects. Contains at least a
            key for 'items'.
        '''
        raise NotImplementedError('subclasses must implement this method')