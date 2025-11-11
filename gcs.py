import os

from google.cloud import storage


# GCS Utils
def download_blob(bucket_name, blob_name):
    """Downloads a blob from GCS.

    Params
    ------
    bucket_name : str
        Name of the bucket to use; no gs:// prefix necessary
    blob_name : str
        Full blob path name in the bucket, e.g. 'foo/more/stuff.txt'

    Returns
    -------
    data : bytes
        Raw data from the storage object.
    """
    storage_client = storage.Client()

    bucket = storage_client.bucket(bucket_name)

    blob = bucket.blob(blob_name)
    return blob.download_as_bytes()


def download_blob_to_file(bucket_name, blob_name, filename):
    """Downloads a blob from GCS.

    Params
    ------
    bucket_name : str
        Name of the bucket to use; no gs:// prefix necessary
    blob_name : str
        Full blob path name in the bucket, e.g. 'foo/more/stuff.txt'
    filename : str
        Local path for writing the file. Will create any intermediary
        directories as needed.
    """
    dirname = os.path.split(filename)[0]
    os.makedirs(dirname, exist_ok=True)
    data = download_blob(bucket_name, blob_name)
    with open(filename, 'wb') as fp:
        fp.write(data)
