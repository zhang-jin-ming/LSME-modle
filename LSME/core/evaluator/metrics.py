"""
HR：回答"是否推荐了正确物品"。

MRR：回答"正确物品是否排得足够靠前"。

NDCG：回答"推荐列表的整体排序质量如何"。
"""
import numpy as np


def hr(rank, k):
    """Hit Rate.
    Args:
        :param rank: A list.
        :param k: A scalar(int).
    :return: hit rate.
    """
    res = 0.0
    for r in rank:
        if r < k:
            res += 1
    return res / len(rank)


def mrr(rank, k):
    """Mean Reciprocal Rank.
    Args:
        :param rank: A list.
        :param k: A scalar(int).
    :return: mrr.
    """
    mrr = 0.0
    for r in rank:
        if r < k:
            mrr += 1 / (r + 1)
    return mrr / len(rank)


def ndcg(rank, k):
    """Normalized Discounted Cumulative Gain.
    Args:
        :param rank: A list.
        :param k: A scalar(int).
    :return: ndcg.
    """
    res = 0.0
    for r in rank:
        if r < k:
            res += 1 / np.log2(r + 2)
    return res / len(rank)

# ============== 新增指标 ============== #
def recall(rank, k):
    """Recall@K: 正样本是否出现在Top-K中（与HR相同，但语义不同）"""
    return np.mean(rank < k)

def coverage(pred_items, all_items):
    """覆盖率 = 推荐的唯一物品数 / 总物品数"""
    recommended_items = set(pred_items)
    return len(recommended_items) / len(all_items)


def diversity(pred_items, item_embeddings):
    """多样性 = 推荐列表的平均余弦距离（1 - 平均相似度）"""
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    # 确保 pred_items 是二维的 (batch_size, k)
    if pred_items.ndim == 1:
        pred_items = np.expand_dims(pred_items, axis=0)

    # 确保 item_embeddings 是二维的 (num_items, embed_dim)
    if item_embeddings.ndim > 2:
        item_embeddings = np.squeeze(item_embeddings)

    batch_diversity = []
    for user_items in pred_items:
        # 获取当前用户的推荐物品嵌入
        items_emb = item_embeddings[user_items]  # (k, embed_dim)

        # 计算余弦相似度
        sim_matrix = cosine_similarity(items_emb)  # (k, k)
        np.fill_diagonal(sim_matrix, 0)  # 忽略自身相似度

        # 计算平均相似度并转换为多样性
        avg_sim = sim_matrix.sum() / (len(user_items) * (len(user_items) - 1))
        batch_diversity.append(1 - avg_sim)

    return np.mean(batch_diversity)

'''
def recall(rank, k, pos_num=1):
    """Recall@K
    Args:
        rank: 正样本的排名（0-based）
        k: Top-K 推荐
        pos_num: 正样本数量（默认为1）
    Returns:
        recall@k
    """
    return np.sum(rank < k) / len(rank)  # 默认每个用户只有一个正样本

def coverage(pred_items, all_items):
    """Coverage
    Args:
        pred_items: 所有推荐物品的集合（去重）
        all_items: 数据集中所有物品的集合
    Returns:
        覆盖率 = len(pred_items) / len(all_items)
    """
    return len(set(pred_items)) / len(set(all_items)) if all_items else 0
    
def diversity(pred_items, item_embeddings, metric='cosine'):
    """Intra-List Diversity
    Args:
        pred_items: 推荐的物品列表（每个用户的推荐列表）
        item_embeddings: 物品的嵌入向量（用于计算相似度）
        metric: 'cosine' 或 'jaccard'
    Returns:
        平均多样性（值越大，多样性越高）
    """
    if metric == 'cosine':
        sim_matrix = np.dot(item_embeddings, item_embeddings.T)
        norms = np.linalg.norm(item_embeddings, axis=1)
        sim_matrix = sim_matrix / (norms[:, None] * norms[None, :])
        diversity_score = 1 - np.mean(sim_matrix)
    elif metric == 'jaccard':
        # 适用于类别数据
        diversity_score = 1 - len(set(pred_items)) / len(pred_items)
    return diversity_score

'''