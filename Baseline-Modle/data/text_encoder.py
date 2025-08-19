import tensorflow as tf
from transformers import BertTokenizer, TFBertModel

class TextEncoder(tf.keras.layers.Layer):
    def __init__(self, max_len=32):
        super().__init__()
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.bert = TFBertModel.from_pretrained('bert-base-uncased')
        self.max_len = max_len
        self.dense = tf.keras.layers.Dense(64)  # 降维到与FISSA嵌入维度一致

    def call(self, texts):
        # 输入：字符串列表 [batch_size] 或 [batch_size, seq_len]
        inputs = self.tokenizer(
            texts.tolist() if hasattr(texts, 'tolist') else texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors="tf"
        )
        outputs = self.bert(inputs)
        pooled = outputs.last_hidden_state[:, 0, :]  # 取[CLS]表征
        return self.dense(pooled)  # [batch_size, 64]

