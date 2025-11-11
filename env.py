import os
import tempfile

from dotenv import load_dotenv

load_dotenv()

__dirname__ = os.path.dirname(__file__)

RECOMMENDER = os.environ.get("MOVIERECS_RECOMMENDER", None)

CACHE_PATH = os.environ.get("MOVIERECS_CACHE_PATH", __dirname__)

ASSET_BUCKET = os.environ.get("MOVIERECS_ASSET_BUCKET",
                              '9b8109b1-e0de-4f87-84de-5922d5501451')

TMDB_API_KEY = os.environ.get("TMDB_API_KEY", None)
