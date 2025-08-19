
import tensorflow as tf


def get_loss(pos_scores, neg_scores, loss_name, gamma=None):
    """完全修正的损失函数"""
    # 确保pos_scores形状为[batch_size, 1]
    if len(pos_scores.shape) == 1:
        pos_scores = tf.expand_dims(pos_scores, axis=1)
    elif pos_scores.shape[-1] != 1:
        pos_scores = tf.expand_dims(pos_scores, axis=-1)

    # 确保neg_scores形状为[batch_size, neg_num]
    if len(neg_scores.shape) == 1:
        neg_scores = tf.expand_dims(neg_scores, axis=1)

    # 扩展pos_scores以匹配neg_scores
    pos_scores = tf.tile(pos_scores, [1, tf.shape(neg_scores)[1]])

    if loss_name == 'bpr_loss':
        loss = tf.reduce_mean(-tf.math.log(tf.nn.sigmoid(pos_scores - neg_scores)))
    elif loss_name == 'hinge_loss':
        loss = tf.reduce_mean(tf.nn.relu(neg_scores - pos_scores + gamma))
    else:  # binary_cross_entropy_loss
        loss = tf.reduce_mean(-tf.math.log(tf.nn.sigmoid(pos_scores)) -
                              tf.math.log(1 - tf.nn.sigmoid(neg_scores))) / 2
    return loss


def bpr_loss(pos_scores, neg_scores):
    """bpr loss.
    Args:
        :param pos_scores: A tensor with shape of [batch_size, 1].
        :param neg_scores: A tensor with shape of [batch_size, neg_num].
    :return:
    """
    loss = tf.reduce_mean(-tf.math.log(tf.nn.sigmoid(pos_scores - neg_scores)))
    return loss


def hinge_loss(pos_scores, neg_scores, gamma=0.5):
    """hinge loss.
    Args:
        :param pos_scores: A tensor with shape of [batch_size, neg_num].
        :param neg_scores: A tensor with shape of [batch_size, neg_num].
        :param gamma: A scalar(int).
    :return:
    """
    loss = tf.reduce_mean(tf.nn.relu(neg_scores - pos_scores + gamma))
    return loss


def binary_cross_entropy_loss(pos_scores, neg_scores):
    """binary cross entropy loss.
    Args:
        :param pos_scores: A tensor with shape of [batch_size, neg_num].
        :param neg_scores: A tensor with shape of [batch_size, neg_num].
    :return:
    """
    loss = tf.reduce_mean(- tf.math.log(tf.nn.sigmoid(pos_scores)) - tf.math.log(1 - tf.nn.sigmoid(neg_scores))) / 2
    return loss


# 在模型定义中
def combined_loss(pos_scores, neg_scores):
    bpr_loss = -tf.math.log_sigmoid(pos_scores - neg_scores)
    ce_loss = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=tf.ones_like(pos_scores),
        logits=pos_scores)
    return bpr_loss + 0.5 * ce_loss