
import numpy as np
from core.evaluator.metrics2 import *

def eval_pos_neg(model, test_data, metric_names, k=10, batch_size=None, item_embeddings=None, item_num=None):
    """支持新指标的评估函数"""
    pred_y = - model.predict(test_data, batch_size)  # 注意负号

    # 获取所有物品ID（用于覆盖率计算）
    all_items = np.arange(item_num) if item_num is not None else None

    # 获取推荐物品（Top-K）
    topk_items = np.argsort(pred_y, axis=1)[:,
                 :k] if 'coverage' in metric_names or 'diversity' in metric_names else None

    return eval_rank(
        pred_y=pred_y,
        metric_names=metric_names,
        k=k,
        topk_items=topk_items,
        item_embeddings=item_embeddings,
        all_items=all_items
    )


def eval_rank(pred_y, metric_names, k, topk_items=None, item_embeddings=None, all_items=None):
    """扩展的评估函数"""
    rank = pred_y.argsort().argsort()[:, 0]  # 正样本的排名
    res_dict = {}

    for name in metric_names:
        if name == 'hr':
            res_dict[name] = hr(rank, k)
        elif name == 'recall':
            res_dict[name] = recall(rank, k)
        elif name == 'coverage':
            if all_items is None or topk_items is None:
                raise ValueError("item_num must be provided for coverage metric")
            res_dict[name] = coverage(topk_items.flatten(), all_items)
        elif name == 'diversity':
            if item_embeddings is None or topk_items is None:
                raise ValueError("item_embeddings must be provided for diversity metric")
            res_dict[name] = diversity(topk_items, item_embeddings)
        elif name == 'mrr':
            res_dict[name] = mrr(rank, k)
        elif name == 'ndcg':
            res_dict[name] = ndcg(rank, k)
        else:
            raise ValueError(f"Unknown metric: {name}")
    return res_dict