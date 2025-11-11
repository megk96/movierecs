import json
import requests
import warnings

from .base import BaseRecommender
from .env import TMDB_API_KEY
from .filters import dedupe, domain_test
from .utils import gid_to_uri
from . import gcs

TMDB_RECS_ENDPOINT = (
    'https://api.themoviedb.org/3/movie/{tmdb_id}/recommendations?'
    'api_key={api_key}&page={page}&language=en-US'
)

if TMDB_API_KEY is None:
    warnings.warn('TMDB_API_KEY is not a set environment variable; '
                  'movierecs.tmdb will not function correctly')


class TMDbRecommender(BaseRecommender):

    VOTE_MIN = 50

    def __init__(self):
        super(TMDbRecommender, self).__init__()

    def get_recommendations(self, query_items, num_items,
                            negative_items=None,
                            entity_set=None, namespace_set=None,
                            depth=None):

        if TMDB_API_KEY is None:
            raise RuntimeError('TMDB_API_KEY is not set; '
                               'cannot get recommendations')

        # Make sure all items are movies, turn into gids
        query_items = [i.split(':')[-1] for i in query_items
                       if i.startswith('tmdb:movie:')]

        if not query_items:
            return []

        # Hard-coded for now, can revisit depth later.
        page = 1
        candidate_votes = {}
        for tmdb_id in query_items:
            resp = requests.get(
                TMDB_RECS_ENDPOINT.format(
                    tmdb_id=tmdb_id,
                    api_key=TMDB_API_KEY,
                    page=page
                )
            )
            data = json.loads(resp.content)

            for item in data['results']:
                if item['vote_count'] < TMDbRecommender.VOTE_MIN:
                    continue

                uri = gid_to_uri('tmdb', 'movie', item['id'])
                candidate_votes[uri] = item['vote_average']

        # Filter results on the given entity set.
        if entity_set is not None:
            candidate_votes = {k: candidate_votes[k] for k in candidate_votes
                               if k.split(':')[1] in entity_set}

        # Order by vote average
        candidate_votes = sorted(candidate_votes.items(),
                                 key=lambda x: x[1], reverse=True)
        candidates = [kv[0] for kv in candidate_votes]
        return dedupe(query_items, candidates)[:num_items]
