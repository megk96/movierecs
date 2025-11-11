import json

from . import env
from . import utils


class BasePool(object):
    ASSET_BUCKET = env.ASSET_BUCKET
    ASSET_PATHS = {}
    CACHE_DIR = env.CACHE_PATH

    def __init__(self):
        super(BasePool, self).__init__()
        self._assets = {}
        self._fetch_assets()
        self._pools = {}

    def _fetch_assets(self):
        self._assets = utils.fetch_assets(
            self.ASSET_PATHS,
            self.CACHE_DIR,
            self.ASSET_BUCKET,
        )

    def keys(self):
        return self.ASSET_PATHS.keys()

    def get(self, pool_name):
        if pool_name not in self._assets:
            raise KeyError(
                "no known pools under '{}', did you mean one of: {}"
                .format(pool_name, self._assets.keys()))

        elif pool_name not in self._pools:
            with open(self._assets[pool_name], 'r') as fp:
                self._pools[pool_name] = set(json.load(fp))

        return self._pools[pool_name]


class LetterboxdTopRated(BasePool):

    ASSET_PATHS = {
        'top_5000': ('movierecs_assets/entity_pools/'
                     'letterboxd_seenloved_support_pool_topn5000.json'),
        'top_10000': ('movierecs_assets/entity_pools/'
                      'letterboxd_seenloved_support_pool_topn10000.json'),
        'top_15000': ('movierecs_assets/entity_pools/'
                      'letterboxd_seenloved_support_pool_topn15000.json'),
        'top_20000': ('movierecs_assets/entity_pools/'
                      'letterboxd_seenloved_support_pool_topn20000.json'),
        'top_25000': ('movierecs_assets/entity_pools/'
                      'letterboxd_seenloved_support_pool_topn25000.json'),
        'top_30000': ('movierecs_assets/entity_pools/'
                      'letterboxd_seenloved_support_pool_topn30000.json'),
        'top_35000': ('movierecs_assets/entity_pools/'
                      'letterboxd_seenloved_support_pool_topn35000.json'),
        'top_40000': ('movierecs_assets/entity_pools/'
                      'letterboxd_seenloved_support_pool_topn40000.json'),
    }
