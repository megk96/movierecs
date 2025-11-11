import gensim.models
from scipy.spatial.distance import cosine
from gensim.models.keyedvectors import (
    _ensure_list,
    _EXTENDED_KEY_TYPES,
)

from gensim import matutils
from functools import cached_property
from loguru import logger
import numpy as np
import os
from sklearn.cluster import KMeans, Birch, AgglomerativeClustering

from .base import BaseRecommender
from .models import Group, Groups, GlobalVibes, Uri
from .filters import dedupe, domain_test

MAX_GROUPS_DEFAULT = 5
RADIUS_MULTIPLIER = 2.5
MAX_THRESHOLD = 0.6


def most_similar(wv, items=None, topn=10, pool=None):
    """Find the top-N most similar keys.

    **NOTE** This method mostly follows gensim.models.keyedvectors implementation,
    with important changes to limiting which vectors in the model are even compared.

    Positive keys contribute positively towards the similarity, negative keys negatively.

    This method computes cosine similarity between a simple mean of the projection
    weight vectors of the given keys and the vectors for each key in the model.
    The method corresponds to the `word-analogy` and `distance` scripts in the original
    word2vec implementation.

    Parameters
    ----------
    wv : gensim.models.keyedvectors.KeyedVectors
        Instantiated and popularted keyed vectors model.
    items : list of (str or int or ndarray) or list of ((str,float) or (int,float) or (ndarray,float)), optional
        List of keys that contribute. If tuple, second element specifies the weight (default `1.0`)
    topn : int, optional
        Number of top-N similar keys to return, when `topn` is int.
    pool : list of (str, int)
        List of keys to restrict results to.

    Returns
    -------
    list of (str, float) or numpy.array
        When `topn` is int, a sequence of (key, similarity) is returned.
    """
    items = _ensure_list(items)

    wv.fill_norms()

    # add weights for each key, if not already present; default to 1.0 for positive and -1.0 for negative keys
    keys = []
    weight = np.ones(len(items))
    for idx, item in enumerate(items):
        if isinstance(item, _EXTENDED_KEY_TYPES):
            keys.append(item)
        else:
            keys.append(item[0])
            weight[idx] = item[1]

    # compute the weighted average of all keys
    try:
        mean = wv.get_mean_vector(
            keys, weight, pre_normalize=True, post_normalize=True, ignore_missing=False
        )
    except ValueError:
        raise ("The dimensions of your query do no match the model.")
    if pool is not None:
        pool = set(pool)
        domain = set(wv.key_to_index.keys())
        pool = pool.intersection(domain)
    else:
        pool = sorted(wv.key_to_index.keys())

    if len(pool) == 0:
        return []

    # It is *critically important* that these two lists stay aligned.
    pool = [k for k in pool if k not in keys]
    slice_idx = np.array([wv.key_to_index[k] for k in pool])

    vectors, norms = wv.vectors[slice_idx], wv.norms[slice_idx]
    dists = np.dot(vectors, mean) / norms

    best_idx = matutils.argsort(dists, topn=topn, reverse=True)
    result = [(pool[i], float(dists[i])) for i in best_idx]
    return result[:topn]


def seedwise_sims_global_rank(wv, query_items, num_items=5, weights=None, pool=None):
    """Use an any2vec model to return multiple recs by querying each
    item separately, and then merging global scores.

    Params
    ------
    query_items : list of str
        String URIs to query the model.
    model : obj with a `.wv.most_similar` method
        as
    num_items : int, default=5
        Number of items to return

    Returns
    -------
    items : list of str
        Ordered list of results.
    """
    if weights is not None:
        query_items = [(i, w) for i, w in zip(query_items, weights)]

    results = []
    for item in query_items:
        results += list(most_similar(wv, [item], topn=num_items, pool=pool))

    # Sort by scores and keep URIs
    sorted_results = sorted(results, key=lambda x: x[1], reverse=True)
    return [kv[0] for kv in sorted_results][:num_items]


def vector_avg_sims(wv, query_items, num_items=5, weights=None, pool=None):
    """Use an embedding model to return multiple recs by querying all seeds together.

    Params
    ------
    wv : KeyedVectors

    query_items : list of movie GIDs

    num_items : int, default=5
        Number of items to return

    Returns
    -------
    items : list of item_dtype
    """
    if weights is not None:
        query_items = [(i, w) for i, w in zip(query_items, weights)]

    candidates = most_similar(wv, query_items, topn=num_items, pool=pool)

    return [kv[0] for kv in candidates][:num_items]


MIMO_METHODS = {
    "seedwise_sims_global_rank": seedwise_sims_global_rank,
    "vector_avg_sims": vector_avg_sims,
}


class ModelStub:
    def __init__(self, keyed_vectors):
        self.wv = keyed_vectors


def load_any2vec_model(filename):
    """Utility for loading saved "any2vec" models. Can handle full model ('.wv')
    or just keyed vectors ('.wordvectors') file formats.

    Params
    ------
    filename : str
        Local file path to load.

    Returns
    -------
    model : Any2Vec or ModelStub
        In-memory model object.
    """
    model_ext = os.path.splitext(filename)[-1]

    if model_ext == ".wv":
        model = gensim.models.Word2Vec.load(filename)
    elif model_ext == ".wordvectors":
        wv = gensim.models.KeyedVectors.load(filename, mmap="r")
        model = ModelStub(wv)
    else:
        raise ValueError("Can't parse provided file format: {}".format(filename))

    return model


class BaseWord2VecRecommender(BaseRecommender):
    ASSET_PATHS = {}
    MIMO_METHOD = "vector_avg_sims"

    def __init__(self, w2v_params=None, query_method=None):
        if w2v_params is not None:
            self.ASSET_PATHS["w2v_params"] = w2v_params

        if query_method is not None:
            if query_method not in MIMO_METHODS:
                raise ValueError(
                    "{} unsupported, expected one of: {}".format(
                        query_method, ", ".join(MIMO_METHODS.keys())
                    )
                )

            self.MIMO_METHOD = query_method

        super(BaseWord2VecRecommender, self).__init__()
        self._model = None
        self._global_groups = None

    @property
    def domain(self):
        if len(self._domain) == 0:
            self._domain = set(self.model.wv.key_to_index)

        return self._domain

    @property
    def model(self):
        if self._model is None:
            self._model = load_any2vec_model(self._assets["w2v_params"])

        return self._model

    @cached_property
    def global_groups(self):
        if self._global_groups is None:
            fname = self._assets.get("global_vibes")
            if fname is None:
                raise ValueError("object has no reference to global groups")

            # Maybe this should just be a list? Or version info should live alongside vibes?
            self._global_groups = GlobalVibes.parse_file(fname).groups
        return self._global_groups

    @cached_property
    def item_assignment_map(self):
        _item_assignment_map = {}
        for group in self.global_groups:
            for item in group.items:
                _item_assignment_map[str(item)] = str(group.uri)
        return _item_assignment_map

    @cached_property
    def group_info_map(self):
        _group_info_map = {}
        for group in self.global_groups:
            _group_info_map[str(group.uri)] = {
                "name": str(group.name),
                "items": [str(item) for item in group.items],
            }
        return _group_info_map

    def get_recommendations(self, query_items, num_items, weights=None, pool=None):
        if any(isinstance(item, str) for item in query_items):
            query_items, missing_items = domain_test(
                self.model.wv.has_index_for, query_items
            )

        if not query_items:
            return []

        candidates = MIMO_METHODS[self.MIMO_METHOD](
            wv=self.model.wv,
            query_items=query_items,
            num_items=num_items,
            weights=weights,
            pool=pool,
        )

        return dedupe(query_items, candidates)[:num_items]

    def domain_test(self, query_items):
        return domain_test(self.model.wv.has_index_for, query_items)

    def pairwise_scores(self, n_items, m_items):
        return [one_to_many_scores(item, m_items, self.model) for item in n_items]

    def group_items(
        self, items, mode="birch", num_groups=None, max_groups=None
    ) -> Groups:
        if not max_groups:
            max_groups = MAX_GROUPS_DEFAULT
        items, missing_items = domain_test(self.model.wv.has_index_for, items)

        if not items:
            # What is a good "error" response here?
            return []

        self.model.wv.fill_norms()
        obs = np.array([self.model.wv.get_vector(k) for k in items])
        fx = GROUP_MODES[mode]
        groups = fx(obs, items, num_groups=num_groups, max_groups=max_groups)
        return Groups(groups=[Group(items=v) for v in groups.values()])

    def assign_items(
        self,
        items_to_assign: list[str],
        groups: Groups | None = None,
        mode: str = "hard",
        sort: bool = False,
    ) -> Groups:
        """
        mode="hard" to perform a hard assignment of movies to designated global vibes, does not need groups arg.
        mode="best" to perform a best match assignment of movies to the Groups passed in the arg.
        """
        items_to_assign, _ = domain_test(self.model.wv.has_index_for, items_to_assign)
        if mode == "best":
            if groups == None:
                raise ("groups is not allowed to be None when mode is best")
            self.model.wv.fill_norms()
            centroids = []
            for group in groups.groups:
                query_items, _ = domain_test(
                    self.model.wv.has_index_for, [str(item) for item in group.items]
                )
                if not query_items:
                    logger.info("No query items present")
                    continue
                centroid = self.model.wv.get_mean_vector(
                    query_items,
                    np.ones(len(query_items)),
                    pre_normalize=True,
                    post_normalize=True,
                    ignore_missing=False,
                )
                max_radius = max(
                    [
                        cosine(self.model.wv.get_vector(item), centroid)
                        for item in query_items
                    ]
                )
                centroids.append((centroid, max_radius))

            assigned_groups = [
                Group(items=[], uri=g.uri, name=g.name) for g in groups.groups
            ]
            for item_to_assign in items_to_assign:
                enum_distances = [
                    (
                        i,
                        get_centroid_distance(
                            c[0], c[1], self.model.wv.get_vector(item_to_assign)
                        ),
                    )
                    for i, c in enumerate(centroids)
                ]
                enum_distances = [
                    idist for idist in enum_distances if idist[1] is not None
                ]
                if len(enum_distances) > 0:
                    idx = sorted(enum_distances, key=lambda pair: pair[1])[0][0]
                    assigned_groups[idx].items.append(Uri(item_to_assign))
            if sort:
                assigned_groups = sorted(
                    assigned_groups, key=lambda d: len(d.items), reverse=True
                )
            return Groups(groups=assigned_groups)
        elif mode == "hard":
            if groups is not None:
                logger.info(
                    "The groups is overridden by the GlobalVibes defined for the package."
                )
            groups_dict = {}
            for item in items_to_assign:
                try:
                    idx = self.item_assignment_map[item]
                    if idx not in groups_dict:
                        groups_dict[idx] = {
                            "name": self.group_info_map[idx]["name"],
                            "items": [],
                        }
                    groups_dict[idx]["items"].append(Uri(item))
                except KeyError:
                    logger.info(
                        f"{item} is not supported by the GlobalVibes so it is skipped"
                    )
            assigned_groups = []
            for uri, group_info in groups_dict.items():
                assigned_groups.append(
                    Group(
                        uri=uri,
                        name=group_info["name"],
                        items=group_info["items"],
                        specimens=self.group_info_map[uri]["items"][:10],
                    )
                )
            if sort:
                assigned_groups = sorted(
                    assigned_groups, key=lambda d: len(d.items), reverse=True
                )
            return Groups(groups=assigned_groups)
        else:
            raise (f"We do not support {mode} mode")

    def group_and_assign_items(self, items_to_group, items_to_assign) -> list[Groups]:
        groups = self.group_items(items_to_group)
        assigned_groups = self.assign_items(
            items_to_assign=items_to_assign, groups=groups, mode="best"
        )
        return [groups, assigned_groups]


def get_centroid_distance(centroid, max_radius, vector_item) -> float | None:
    dist = cosine(centroid, vector_item)
    threshold = max(max_radius * RADIUS_MULTIPLIER, MAX_THRESHOLD)
    if dist > threshold:
        logger.debug(f"Centroid distance exceeds threshold: {dist}")
        return None
    return dist


def one_to_many_scores(item, m_items, model):
    model.wv.fill_norms()

    scores = [None] * len(m_items)
    if not model.wv.has_index_for(item):
        return scores

    item_idx = model.wv.get_index(item)
    item_vec = model.wv.vectors[item_idx] / model.wv.norms[item_idx]

    items_with_idx = [i for i, key in enumerate(m_items) if model.wv.has_index_for(key)]
    if len(items_with_idx) == 0:
        return scores

    model_idx = [model.wv.get_index(m_items[i]) for i in items_with_idx]
    vectors = np.asarray([model.wv.vectors[i] for i in model_idx])
    norms = np.asarray([model.wv.norms[i] for i in model_idx])
    scores_indomain = np.dot(vectors, item_vec) / norms
    for i, s in zip(items_with_idx, scores_indomain):
        scores[i] = s

    return scores


def random_groups(obs, keys, num_groups=None, max_groups=MAX_GROUPS_DEFAULT):
    if not num_groups:
        num_groups = min(int(np.floor(np.sqrt(len(keys)))), max_groups)

    groups = {i: [] for i in range(num_groups)}
    index = np.random.permutation(len(keys))
    for n, i in enumerate(index):
        groups[n % num_groups].append(keys[i])

    return groups


def get_sorted_groups_from_model(keys, obs, model):
    labels = model.predict(obs)
    transformed = model.transform(obs)
    centroid_distances = [t[labels[i]] for i, t in enumerate(transformed)]
    groups = {}
    for entity, label in zip(zip(keys, centroid_distances), labels):
        if label not in groups:
            groups[label] = []
        groups[label].append(entity)
    for label, group in groups.items():
        sorted_list = [t[0] for t in sorted(group, key=lambda x: x[1])]
        groups[label] = sorted_list
    return groups


def get_groups_from_labels(keys, labels):
    groups = {}
    for key, label in zip(keys, labels):
        if label not in groups:
            groups[label] = []
        groups[label].append(key)
    return groups


def kmeans_cluster(obs, keys, num_groups=None, max_groups=MAX_GROUPS_DEFAULT):
    if not num_groups:
        num_groups = min(int(np.floor(np.sqrt(len(keys)))), max_groups)
    model = KMeans(n_clusters=num_groups, random_state=42).fit(obs)
    return get_sorted_groups_from_model(keys, obs, model)


def agglomerative_cluster(obs, keys, num_groups=None, max_groups=MAX_GROUPS_DEFAULT):
    distance_threshold = 0.6
    if num_groups is not None:
        distance_threshold = None
    labels = AgglomerativeClustering(
        affinity="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
        n_clusters=num_groups,
    ).fit_predict(obs)

    return get_groups_from_labels(keys, labels)


def birch_cluster(obs, keys, num_groups=None, max_groups=MAX_GROUPS_DEFAULT):
    if not num_groups:
        num_groups = min(int(np.floor(np.sqrt(len(keys)))), max_groups)

    model = Birch(threshold=0.1, n_clusters=num_groups).fit(obs)

    return get_sorted_groups_from_model(keys, obs, model)


GROUP_MODES = {
    "kmeans": kmeans_cluster,
    "agglomerative": agglomerative_cluster,
    "birch": birch_cluster,
    "random": random_groups,
}


class MovieRecommender(BaseWord2VecRecommender):
    ASSET_PATHS = {"w2v_params": "movierecs_assets/w2v_seenloved/w2v_params_df56d5.wv"}
    MIMO_METHOD = "vector_avg_sims"


class MoviePersonRecommender(BaseWord2VecRecommender):
    ASSET_PATHS = {
        "w2v_params": "movierecs_assets/w2v_seenloved_0x25_weights/w2v_params.wv"
    }
    MIMO_METHOD = "vector_avg_sims"


class LetterboxdRecommenderV5(BaseWord2VecRecommender):
    ASSET_PATHS = {
        "w2v_params": "movierecs_assets/w2v_letterboxd_df56d5_v5/w2v_params.wv"
    }
    MIMO_METHOD = "vector_avg_sims"


class LetterboxdRecommenderV6(BaseWord2VecRecommender):
    ASSET_PATHS = {
        "w2v_params": "movierecs_assets/w2v_letterboxd_df56d5_v6/w2v_params.wv"
    }
    MIMO_METHOD = "vector_avg_sims"


class LetterboxdListRecommenderV1(BaseWord2VecRecommender):
    ASSET_PATHS = {
        "w2v_params": "movierecs_assets/w2v_letterboxd_lists_v1/w2v_params.wv",
        "global_vibes": "movierecs_assets/global_vibes/kmeans-clusters-286-named-20230406.json",
    }
    MIMO_METHOD = "vector_avg_sims"


class GPTAdaRecommenderV1(BaseWord2VecRecommender):
    ASSET_PATHS = {
        "w2v_params": "movierecs_assets/w2v_multientity_ada/multientity-ada-sample-20230503-3000.wordvectors"
    }
    MIMO_METHOD = "vector_avg_sims"


class GPTAdaRecommender(GPTAdaRecommenderV1):
    pass


class LetterboxdRecommender(LetterboxdRecommenderV6):
    pass


class LetterboxdListRecommender(LetterboxdListRecommenderV1):
    pass


class LetterboxdComboRecommender(LetterboxdListRecommender):
    LIST_CUT = 500

    def __init__(self, w2v_params=None, query_method=None):
        super().__init__(w2v_params, query_method)
        self._taste_model = LetterboxdRecommender()

    def get_recommendations(self, query_items, num_items, weights=None, pool=None):
        list_pool = super().get_recommendations(
            query_items, self.LIST_CUT, weights, pool
        )
        return self._taste_model.get_recommendations(
            query_items, num_items, pool=list_pool
        )
