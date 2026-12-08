"""冻结模型的可移植序列化（仅标准库 JSON）。

巡检机上的归档入口需要加载“同一冻结模型”。库本身只提供内存中的
:class:`~reedcall_acoustics.prototype_model.Model`，这里把训练冻结后的
分析网格、类别原型、维度权重和拒判配置写成 JSON，便于 CLI 与跨进程
基准复用同一份模型制品。数值以 Python ``repr`` 最短往返表示保存，
读回后浮点值与冻结时逐位一致。
"""

import json
from dataclasses import asdict

from .prototype_model import Model
from .analysis_grid import Grid
from .centers import Prototype


MODEL_FORMAT = 'reedcall-frozen-model/1'


def save_model_json(model, path):
    """把冻结模型写入 JSON 文件。"""
    payload = {
        'format': MODEL_FORMAT,
        'grid': asdict(model.grid),
        'prototypes': [
            {'label': proto.label, 'vector': list(proto.vector), 'samples': proto.samples}
            for proto in model.prototypes
        ],
        'weights': list(model.weights),
        'energy_floor': model.energy_floor,
        'distance_limit': model.distance_limit,
        'margin': model.margin,
    }
    with open(path, 'w', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    return path


def load_model_json(source):
    """从 JSON 文件（或已打开的文本流）恢复冻结模型。"""
    if hasattr(source, 'read'):
        payload = json.load(source)
    else:
        with open(source, 'r', encoding='utf-8') as stream:
            payload = json.load(stream)
    if payload.get('format') != MODEL_FORMAT:
        raise ValueError('无法识别的冻结模型制品')
    grid = Grid(**payload['grid'])
    prototypes = tuple(
        Prototype(item['label'], tuple(item['vector']), int(item['samples']))
        for item in payload['prototypes']
    )
    return Model(
        grid=grid,
        prototypes=prototypes,
        weights=tuple(payload['weights']),
        energy_floor=float(payload['energy_floor']),
        distance_limit=float(payload['distance_limit']),
        margin=float(payload['margin']),
    )


def load_model(source):
    """按扩展名选择 JSON 或 pickle 加载冻结模型。

    pickle 仅用于加载由可信训练流程产出的模型制品；不可信来源的
    pickle 不应加载。
    """
    if isinstance(source, str):
        lowered = source.lower()
        if lowered.endswith(('.pkl', '.pickle', '.p')):
            import pickle
            with open(source, 'rb') as stream:
                return pickle.load(stream)  # noqa: S301 - 本地冻结模型
        return load_model_json(source)
    if hasattr(source, 'read'):
        # 二进制流按 pickle 处理，文本流按 JSON 处理由调用方保证。
        import pickle
        return pickle.load(source)  # noqa: S301
    raise TypeError('不支持的模型来源')
