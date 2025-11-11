import os

from . import gcs


def gid_to_uri(namespace, entity, gid):
    return '{}:{}:{}'.format(namespace, entity, gid)


def uri_to_gid(uri, dtype=str):
    return dtype(uri.split(':')[-1])


def groupby_values(x):
    y = {}
    for k, v in x.items():
        if v is None:
            continue
        if v not in y:
            y[v] = []
        y[v].append(k)
    return y


def dedupe_index_on_group(items, scores, groups):
    '''Return the integer position of de-duped items, based on grouping assignments.

    Params
    ------
    items : list
        Sequence of items to dedupe, via index
    scores : list of numbers
        Values to break ties (high to low) within groups.
    groups : dict
        Mapping of items to groups.

    Returns
    -------
    index : list of int
        Positions in `items` that correspond to "winning" items from groups or
        null group assignments. If all items belong to the same group, this is
        equivalent to argmax(items | scores).
    '''
    index = []
    grouped_items = {}
    for n, (i, s) in enumerate(zip(items, scores)):
        g = groups.get(i)
        if g is None:
            index.append(n)
            continue
        if g not in grouped_items:
            grouped_items[g] = []
        grouped_items[g] += [(s, n)]

    index += [sorted(grouped_items[g], reverse=True)[0][1]
              for g in grouped_items]

    return sorted(index)


def fetch_assets(asset_paths, cache_dir, asset_bucket):
    assets = {}
    for key, path in asset_paths.items():
        if os.path.exists(path):
            # Is a local file, move on
            local_path = path

        else:
            # Is not a local file, prepare to cache
            local_path = os.path.join(cache_dir, path)

            if not os.path.exists(local_path):
                # If not cached...
                # TODO: Should do some test for existence in GCS here
                gcs.download_blob_to_file(asset_bucket, path, local_path)

        assets[key] = local_path

    return assets
