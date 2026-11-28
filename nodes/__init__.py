from .loaders import NODES as LOADER_NODES
from .ray import NODES as RAY_ATTN_NODES

NODES = [
    *RAY_ATTN_NODES,
    *LOADER_NODES,
]
