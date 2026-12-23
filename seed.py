from torch import manual_seed
from random import seed as py_seed
from numpy.random import seed as np_seed, default_rng
from hashlib import sha256

def set_seed(_seed):
    num_seed = int.from_bytes(sha256(_seed.encode("utf-8")).digest()[:4], "big")
    manual_seed(num_seed)
    default_rng(num_seed)
    py_seed(num_seed)
    np_seed(num_seed)