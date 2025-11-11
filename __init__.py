import os
from loguru import logger

from .env import RECOMMENDER

from .any2vec import (
    MovieRecommender,
    MoviePersonRecommender,
    LetterboxdRecommender,
    LetterboxdRecommenderV5,
    LetterboxdListRecommender,
    LetterboxdComboRecommender,
    GPTAdaRecommender,
)
from .tmdb import TMDbRecommender
from .pools import LetterboxdTopRated

__RECOMMENDERS = (
    MovieRecommender,
    LetterboxdRecommender,
    LetterboxdRecommenderV5,
    MoviePersonRecommender,
    TMDbRecommender,
    LetterboxdListRecommender,
    LetterboxdComboRecommender,
    GPTAdaRecommender,
)

__AVAILABLE_RECOMMENDERS__ = {getattr(T, "__name__"): T for T in __RECOMMENDERS}

# Define a singleton recommender for the library
ACTIVE_RECOMMENDER = LetterboxdListRecommender.__name__
if RECOMMENDER is not None:
    ACTIVE_RECOMMENDER = RECOMMENDER


def version_info():
    return __active_recommender__.VERSION


def available_recommenders():
    return list(__AVAILABLE_RECOMMENDERS__.keys())


def get_recommender(name, **kwargs):
    return __AVAILABLE_RECOMMENDERS__[name](**kwargs)


def set_active_recommender(name):
    # -- Note from past merge conflict --
    # The recs-demo may rely on movierecs.recommender, rather than the
    # (preferred) private __active_recommender__
    # The former is commented below, in case this needs to be fixed.

    global __active_recommender__
    global get_recommendations
    global pairwise_scores
    global group_items
    global group_and_assign_items
    global assign_items
    global ACTIVE_RECOMMENDER

    ACTIVE_RECOMMENDER = name
    __active_recommender__ = __AVAILABLE_RECOMMENDERS__[name]()
    logger.debug(f"The active recommender is {__active_recommender__}")
    # Alias important methods to the module from the singleton
    get_recommendations = __active_recommender__.get_recommendations
    pairwise_scores = __active_recommender__.pairwise_scores
    group_items = __active_recommender__.group_items
    group_and_assign_items = __active_recommender__.group_and_assign_items
    assign_items = __active_recommender__.assign_items


set_active_recommender(ACTIVE_RECOMMENDER)
