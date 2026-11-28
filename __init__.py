from comfy_api.latest import ComfyExtension

from .nodes import NODES as RAY_NODES


class ComfyUIRayAttentionExtension(ComfyExtension):

    async def get_node_list(self):
        return [
            *RAY_NODES,
        ]


async def comfy_entrypoint():
    return ComfyUIRayAttentionExtension()
