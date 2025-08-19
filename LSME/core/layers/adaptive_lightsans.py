import tensorflow as tf
from tensorflow.keras.layers import Layer
import math

tf.keras.backend.set_floatx('float32')

class AdaptiveLightSANs(Layer):
    """自适应窗口大小的LightSANs层
    改进点：
    1. 窗口大小随序列长度自适应调整
    2. 低秩维度可根据嵌入维度和超参数灵活调整
    3. 增加了位置感知的窗口大小调整
    """
    def __init__(self, d_model, num_heads, min_window_size=3, max_window_size=15, 
                 window_ratio=0.2, low_rank_factor=4, min_low_rank=8):
        super(AdaptiveLightSANs, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.min_window_size = min_window_size
        self.max_window_size = max_window_size
        self.window_ratio = window_ratio  # 窗口大小占序列长度的比例
        self.low_rank_factor = low_rank_factor  # 低秩维度因子
        self.min_low_rank = min_low_rank  # 最小低秩维度
        self.depth = d_model // num_heads

    def build(self, input_shape):
        # 低秩投影矩阵
        self.P_q = self.add_weight(name='P_q', shape=(self.d_model, self.low_rank),
                                  initializer='glorot_uniform')
        self.P_k = self.add_weight(name='P_k', shape=(self.d_model, self.low_rank),
                                  initializer='glorot_uniform')
        # 输出变换
        self.W_o = self.add_weight(name='W_o', shape=(self.low_rank, self.d_model),
                                  initializer='glorot_uniform')
        # 窗口自适应参数
        self.window_attention = self.add_weight(name='window_attention', shape=(self.d_model, 1),
                                               initializer='glorot_uniform')

    def call(self, inputs):
        seq_embed, mask = inputs  # seq_embed: (B, L, D), mask: (B, L)

        B = tf.shape(seq_embed)[0]
        L = tf.shape(seq_embed)[1]
        D = self.d_model

        # 动态计算低秩维度
        self.low_rank = max(self.min_low_rank, D // self.low_rank_factor)

        # 动态计算窗口大小 - 基于序列长度和内容
        # 1. 基于序列长度的窗口
        len_based_window = tf.cast(L * self.window_ratio, tf.int32)
        len_based_window = tf.clip_by_value(len_based_window, self.min_window_size, self.max_window_size)

        # 2. 基于内容的窗口调整
        # 计算序列的重要性得分
        seq_importance = tf.matmul(tf.reshape(seq_embed, [-1, D]), self.window_attention)
        seq_importance = tf.reshape(seq_importance, [B, L])
        # 计算注意力权重的方差，衡量序列的多样性
        attention_var = tf.math.reduce_variance(seq_importance, axis=1, keepdims=True)
        # 归一化方差
        max_var = tf.math.reduce_max(attention_var)
        min_var = tf.math.reduce_min(attention_var)
        normalized_var = (attention_var - min_var) / (max_var - min_var + 1e-8)
        # 根据方差调整窗口大小 (多样性高则增大窗口)
        var_based_window = tf.cast(self.min_window_size + 
                                  (self.max_window_size - self.min_window_size) * normalized_var, tf.int32)
        var_based_window = tf.reshape(var_based_window, [B, 1])

        # 3. 最终窗口大小 (取两种方法的平均值)
        window_size = (len_based_window + var_based_window) // 2
        # 确保窗口大小至少为1
        window_size = tf.maximum(window_size, 1)

        # 类型转换确保一致
        mask = tf.cast(mask, tf.int32)

        # 对每个样本应用不同的窗口大小
        outputs = []
        for i in range(B):
            # 获取当前样本的窗口大小
            curr_window = window_size[i, 0]
            # 对当前样本进行padding
            curr_seq = seq_embed[i:i+1, :, :]
            curr_mask = mask[i:i+1, :]

            # 计算需要的padding长度
            pad_len = tf.maximum(0, curr_window - 1)
            paddings = [[0, 0], [0, pad_len], [0, 0]]
            padded = tf.pad(curr_seq, paddings)

            # 分割窗口
            windows = tf.signal.frame(padded, curr_window, 1, axis=1)  # (1, L, W, D)

            # 低秩投影
            Q = tf.einsum('blwd,dr->blwr', windows, self.P_q)
            K = tf.einsum('blwd,dr->blwr', windows, self.P_k)

            # 注意力计算
            attn = tf.matmul(Q, K, transpose_b=True) / tf.sqrt(tf.cast(self.low_rank, tf.float32))

            # 掩码处理
            padded_mask = tf.pad(curr_mask, [[0, 0], [0, pad_len]])
            mask_windows = tf.signal.frame(padded_mask, curr_window, 1, axis=1)  # (1, L, W)
            mask_windows = tf.reduce_min(mask_windows, axis=-1, keepdims=True)  # (1, L, 1)
            mask_windows = tf.expand_dims(mask_windows, -1)  # (1, L, 1, 1)

            paddings = tf.ones_like(attn) * (-2 ** 32 + 1)
            attn = tf.where(tf.equal(mask_windows, 0), paddings, attn)
            attn = tf.nn.softmax(attn, axis=-1)

            # 输出聚合
            V = tf.einsum('blwd,dr->blwr', windows, self.P_k)
            output = tf.matmul(attn, V)  # (1, L, W, r)
            output = tf.einsum('blwr,rd->blwd', output, self.W_o)

            # 获取最后一个有效位置
            last_valid = tf.cast(tf.reduce_sum(curr_mask, axis=1) - 1, tf.int32)  # (1,)
            batch_indices = tf.range(1, dtype=tf.int32)[:, None]  # (1, 1)

            # 拼接索引
            gather_indices = tf.concat([batch_indices, last_valid[:, None]], axis=1)  # (1, 2)

            # 收集输出
            sample_output = tf.gather_nd(output[:, :, -1, :], gather_indices)  # (1, D)
            outputs.append(sample_output)

        # 拼接所有样本的输出
        final_output = tf.concat(outputs, axis=0)  # (B, D)

        return final_output