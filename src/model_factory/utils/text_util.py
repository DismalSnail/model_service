import os

from src.model_factory.loader.data_split import Selector


from multiprocessing import Pool
import numpy as np

from src.model_factory.utils.wdtypes import (
    List,
    Optional,
    Collection
)

def get_texts(
        texts: List[str],
        n_cpus: Optional[int] = None
) -> List[List[str]]:

    num_cpus = n_cpus if n_cpus is not None else os.cpu_count()

    if num_cpus <= 1:
        return _process_all_1(texts)

    with Pool(num_cpus) as p:
        partitioned_texts = partition_by_cores(texts, num_cpus)
        results = p.map(_process_all_1, partitioned_texts)
        res = sum(results, [])
    return res

def pad_sequences(
    seq: List[int], maxlen: int, pad_first: bool = True, pad_idx: int = 1
) -> np.ndarray:

    if len(seq) == 0:
        return np.zeros(maxlen, dtype="int32") + pad_idx
    elif len(seq) >= maxlen:
        res = np.array(seq[-maxlen:]).astype("int32")
        return res
    else:
        res = np.zeros(maxlen, dtype="int32") + pad_idx
        if pad_first:
            res[-len(seq) :] = seq
        else:
            res[: len(seq) :] = seq
        return res

def _process_all_1(texts):
    return [process_text(str(t)) for t in texts]

def process_text(text):
    common_split = Selector(text).select(split_type='cn')
    return common_split.split(text)

def partition(a: Collection, sz: int) -> List[Collection]:
    "Split iterables `a` in equal parts of size `sz`"
    return [a[i : i + sz] for i in range(0, len(a), sz)]  # type: ignore


def partition_by_cores(a: Collection, n_cpus: int) -> List[Collection]:
    "Split data in `a` equally among `n_cpus` cores"
    return partition(a, len(a) // n_cpus + 1)