
import tensorflow as tf
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 关键！强制使用CPU
from tensorflow.keras import Model
from tensorflow.keras.layers import Embedding, Input, LayerNormalization, Dropout
from tensorflow.keras.regularizers import l2

from core.layers import TransformerEncoder, MoEGating, LightSANs
from core.models.losses import get_loss


class LSME(Model):
    def __init__(self, item_num, embed_dim, seq_len=100, blocks=2, num_heads=2, ffn_hidden_unit=128,
                 dnn_dropout=0.2, layer_norm_eps=1e-6, use_l2norm=False,
                 loss_name="binary_entropy_loss", gamma=0.5, embed_reg=0.2, seed=None, num_experts=5
                 ):
        """LSME, Sequential Recommendation Model.
        Args:
            :param item_num: An integer type. The largest item index + 1.
            :param embed_dim: An integer type. Embedding dimension of item vector.
            :param seq_len: An integer type. The length of the input sequence.
            :param blocks: An integer type. The Number of blocks.
            :param num_heads: An integer type. The Number of attention heads.
            :param ffn_hidden_unit: An integer type. Number of hidden unit in FFN.
            :param dnn_dropout: Float between 0 and 1. Dropout of user and item MLP layer.
            :param layer_norm_eps: A float type. Small float added to variance to avoid dividing by zero.
            :param use_l2norm: A boolean. Whether user embedding, item embedding should be normalized or not.
            :param loss_name: A string. You can specify the current point-loss function 'binary_cross_entropy_loss' or
            pair-loss function as 'bpr_loss'、'hinge_loss'.
            :param gamma: A float type. If hinge_loss is selected as the loss function, you can specify the margin.
            :param embed_reg: A float type. The regularizer of embedding.
            :param seed: A Python integer to use as random seed.
        """
        super(LSME, self).__init__()
        # item embedding
        self.item_embedding = Embedding(input_dim=item_num,
                                        input_length=1,
                                        output_dim=embed_dim,
                                        embeddings_initializer='random_normal',
                                        embeddings_regularizer=l2(embed_reg))
        self.pos_embedding = Embedding(input_dim=seq_len,
                                       input_length=1,
                                       output_dim=embed_dim,
                                       embeddings_initializer='random_normal',
                                       embeddings_regularizer=l2(embed_reg))
        # item2 embedding, not share embedding
        self.item2_embedding = Embedding(input_dim=item_num,
                                         input_length=1,
                                         output_dim=embed_dim,
                                         embeddings_initializer='random_normal',
                                         embeddings_regularizer=l2(embed_reg))
        # encoder
        self.encoder_layer = [TransformerEncoder(embed_dim, num_heads, ffn_hidden_unit,
                                                 dnn_dropout, layer_norm_eps) for _ in range(blocks)]

        # 使用LightSANs替代原来的LBA
        self.light_sans = LightSANs(
            d_model=embed_dim,
            num_heads=num_heads,  # 使用传入的num_heads参数
            window_size=8,  # 可调参数
            low_rank=max(8, embed_dim // 4)  # 低秩维度不小于8
            # window_size=10,  # 增大窗口捕捉更长期依赖
            # low_rank=32  # 增加秩提升表达能力
        )

        # layer normalization
        self.layer_norm = LayerNormalization()
        # dropout
        self.dropout = Dropout(dnn_dropout)
        # norm
        self.use_l2norm = use_l2norm
        # loss name
        self.loss_name = loss_name
        self.gamma = gamma
        # seq_len
        self.seq_len = seq_len
        # seed
        tf.random.set_seed(seed)
        self.moe_gate = MoEGating(num_experts=num_experts, expert_dim=embed_dim * 2)  # 加大专家维度

    def call(self, inputs):
        # seq info
        seq_embed = self.item_embedding(inputs['click_seq'])  # (None, seq_len, dim)
        # mask
        mask = tf.cast(tf.not_equal(inputs['click_seq'], 0), dtype=tf.float32)  # (None, seq_len)
        # pos encoding
        pos_encoding = tf.expand_dims(self.pos_embedding(tf.range(self.seq_len)), axis=0)  # (1, seq_len, embed_dim)
        seq_embed += pos_encoding  # (None, seq_len, embed_dim), broadcasting

        seq_embed = self.dropout(seq_embed)
        seq_embed = self.layer_norm(seq_embed)
        att_outputs = seq_embed  # (None, seq_len, embed_dim)
        att_outputs *= tf.expand_dims(mask, axis=-1)

        # transformer encoder part
        for block in self.encoder_layer:
            att_outputs = block([att_outputs, tf.expand_dims(mask, axis=-1)])  # (None, seq_len, embed_dim)
            att_outputs *= tf.expand_dims(mask, axis=-1)

        pos_info = self.item_embedding(tf.reshape(inputs['pos_item'], [-1, ]))  # (None, dim)
        neg_info = self.item_embedding(inputs['neg_item'])  # (None, neg_num, dim)

        # 使用LightSANs获取全局信息
        global_info = self.light_sans([seq_embed, mask])  # (None, embed_dim)
        global_info = tf.expand_dims(global_info, axis=1)  # (None, 1, embed_dim)
        global_info = tf.tile(global_info, [1, inputs['neg_item'].shape[1] + 1, 1])  # (None, 1+neg_num, embed_dim)

        # 获取局部信息
        local_info = tf.slice(att_outputs, [0, self.seq_len - 1, 0], [-1, 1, -1])  # (None, 1, embed_dim)
        local_info = tf.tile(local_info, [1, inputs['neg_item'].shape[1] + 1, 1])  # (None, 1+neg_num, embed_dim)

        # 准备MoE输入
        seq_slice = tf.slice(seq_embed, [0, self.seq_len - 1, 0], [-1, 1, -1])  # (None, 1, embed_dim)
        tiled_seq = tf.tile(seq_slice, [1, inputs['neg_item'].shape[1] + 1, 1])  # (None, 1+neg_num, embed_dim)

        candidate_emb = tf.concat([
            tf.expand_dims(self.item_embedding(inputs['pos_item']), axis=1),
            self.item_embedding(inputs['neg_item'])
        ], axis=1)  # (None, 1+neg_num, embed_dim)

        # 确保所有输入维度一致
        moe_inputs = tf.concat([
            tiled_seq,  # (None, 1+neg_num, embed_dim)
            local_info,  # (None, 1+neg_num, embed_dim)
            candidate_emb  # (None, 1+neg_num, embed_dim)
        ], axis=-1)  # (None, 1+neg_num, 3*embed_dim)

        weights = self.moe_gate(moe_inputs)  # (None, 1+neg_num, 1)

        # 计算加权融合
        user_info = local_info * weights + global_info * (1 - weights)  # (None, 1+neg_num, embed_dim)

        if self.use_l2norm:
            pos_info = tf.math.l2_normalize(pos_info, axis=-1)
            neg_info = tf.math.l2_normalize(neg_info, axis=-1)
            user_info = tf.math.l2_normalize(user_info, axis=-1)

        # 计算分数
        pos_scores = tf.reduce_sum(
            user_info[:, 0, :] * pos_info,  # 直接取第一个位置
            axis=-1, keepdims=True
        )  # 形状为[batch_size, 1]

        neg_scores = tf.reduce_sum(
            user_info[:, 1:, :] * neg_info,
            axis=-1
        )  # 形状为[batch_size, neg_num]

        self.add_loss(get_loss(pos_scores, neg_scores, self.loss_name, self.gamma))
        return tf.concat([pos_scores, neg_scores], axis=-1)

    def summary(self):
        inputs = {
            'click_seq': Input(shape=(self.seq_len,), dtype=tf.int32),
            'pos_item': Input(shape=(), dtype=tf.int32),
            'neg_item': Input(shape=(1,), dtype=tf.int32)  # suppose neg_num=1
        }
        Model(inputs=inputs, outputs=self.call(inputs)).summary()


# 使用示例
