import os
import re
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
# from sentence_transformers import SentenceTransformer, models
from typing import Dict, Optional

try:
    from sentence_transformers import models, SentenceTransformer

    print("成功导入sentence-transformers")
    assert hasattr(models, 'Transformer'), "models模块不完整"
except (ImportError, AssertionError) as e:
    print(f"警告：sentence-transformers加载失败 - {str(e)}")

    # 更完整的降级方案
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import PCA


    class DummyTransformer:
        def __init__(self, *args, **kwargs):
            self.vectorizer = TfidfVectorizer(max_features=768)
            self.pca = PCA(n_components=50)

        def encode(self, texts, show_progress_bar=False):
            vectors = self.vectorizer.fit_transform(texts).toarray()
            return self.pca.fit_transform(vectors)

        def get_word_embedding_dimension(self):
            return 50


    models = type('mock', (), {
        'Transformer': DummyTransformer,
        'Pooling': lambda *args, **kwargs: None  # 返回空对象
    })
    SentenceTransformer = lambda modules: DummyTransformer()

class FeatureProcessor:
    def __init__(self, data_dir=None):
        """初始化特征处理器"""
        # 设置默认路径（兼容绝对路径和相对路径）
        self.data_dir = data_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            'data/ml-1m'
        )

    def load_or_extract_features(self, force_extract=False):
        """加载或提取特征"""
        user_feature_path = os.path.join(self.data_dir, "user_features.csv")
        item_feature_path = os.path.join(self.data_dir, "item_features.csv")

        if not force_extract and os.path.exists(user_feature_path) and os.path.exists(item_feature_path):
            print("Loading pre-computed features...")
            self.user_features = pd.read_csv(user_feature_path).set_index('UserID')
            self.item_features = pd.read_csv(item_feature_path).set_index('MovieID')
        else:
            print("Extracting features from raw data...")
            self._extract_features()

        return self

    def _extract_features(self):
        """从原始数据提取特征"""
        # 用户特征处理
        users = pd.read_csv(
            os.path.join(self.data_dir, "users.dat"),
            sep='::',
            header=None,
            names=['UserID', 'Gender', 'Age', 'JobID', 'Zip-code'],
            engine='python'
        )

        # 电影特征处理
        movies = pd.read_csv(
            os.path.join(self.data_dir, "movies.dat"),
            sep='::',
            header=None,
            names=['MovieID', 'Title', 'Genres'],
            engine='python',
            encoding='ISO-8859-1'
        )

        # 处理用户特征
        self.user_features = self._process_user_features(users)

        # 处理电影特征
        self.item_features = self._process_movie_features(movies)

        # 保存特征
        self.user_features.to_csv(os.path.join(self.data_dir, "user_features.csv"))
        self.item_features.to_csv(os.path.join(self.data_dir, "item_features.csv"))

    def _process_user_features(self, users_df: pd.DataFrame) -> pd.DataFrame:
        """处理用户特征"""
        # 性别编码
        gender_map = {'F': 0, 'M': 1}
        users_df['Gender'] = users_df['Gender'].map(gender_map)

        # 年龄编码（保持有序性）
        age_map = {val: ii for ii, val in enumerate(sorted(set(users_df['Age'])))}
        users_df['Age'] = users_df['Age'].map(age_map)

        # 邮编编码
        zip_encoder = LabelEncoder()
        users_df['Zip-code'] = zip_encoder.fit_transform(users_df['Zip-code'])

        # 职业One-Hot编码
        job_onehot = pd.get_dummies(users_df['JobID'], prefix='job')
        users_df = pd.concat([users_df, job_onehot], axis=1)

        return users_df.drop(['JobID'], axis=1).set_index('UserID')

    def _process_movie_features(self, movies_df: pd.DataFrame, embed_dim: int = 50) -> pd.DataFrame:
        """处理电影特征"""
        # 处理标题（移除年份）
        pattern = re.compile(r'^(.*)\((\d+)\)$')
        movies_df['Title'] = movies_df['Title'].apply(
            lambda x: pattern.match(x).group(1).strip() if pattern.match(x) else x
        )

        # 处理电影类型
        genres = [
            'Action', 'Adventure', 'Animation', "Children's", 'Comedy', 'Crime',
            'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical',
            'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
        ]

        movies_df['Genres'] = movies_df['Genres'].apply(lambda x: x.split('|'))
        for genre in genres:
            movies_df[genre] = movies_df['Genres'].apply(lambda x: 1 if genre in x else 0)

        # 如果不需要文本特征，可以注释掉这部分以加快处理速度
        if embed_dim > 0:
            if models.Pooling is not None:  # 原始模式
                # 修改 features.py 中的模型加载代码D:/bert-base-uncased
                model_path = "D:/bert-base-uncased"  # 替换为你的实际路径
                word_embedding_model = models.Transformer(model_path, max_seq_length=16)
                pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
                sentence_model = SentenceTransformer(modules=[word_embedding_model, pooling_model])
            else:  # 降级模式
                sentence_model = SentenceTransformer()

            print("Generating title embeddings...")
            title_encoded = sentence_model.encode(movies_df['Title'].tolist(), show_progress_bar=True)

            # 降维处理
            from sklearn.decomposition import PCA
            pca = PCA(n_components=embed_dim)
            title_embeddings = pca.fit_transform(title_encoded)

            # 添加降维后的嵌入特征
            for i in range(embed_dim):
                movies_df[f'title_embed_{i}'] = title_embeddings[:, i]

        return movies_df.drop(['Title', 'Genres'], axis=1).set_index('MovieID')

    def get_user_features(self, user_ids) -> Optional[np.ndarray]:
        """获取指定用户的特征"""
        if self.user_features is None:
            return None
        return self.user_features.loc[user_ids].values

    def get_item_features(self, item_ids) -> Optional[np.ndarray]:
        """获取指定物品的特征"""
        if self.item_features is None:
            return None
        return self.item_features.loc[item_ids].values

    @property
    def user_feature_dim(self) -> int:
        """返回用户特征维度"""
        return len(self.user_features.columns) if self.user_features is not None else 0

    @property
    def item_feature_dim(self) -> int:
        """返回物品特征维度"""
        return len(self.item_features.columns) if self.item_features is not None else 0


# 示例用法
if __name__ == "__main__":
    processor = FeatureProcessor().load_or_extract_features()
    print(f"User features shape: {processor.user_features.shape}")
    print(f"Item features shape: {processor.item_features.shape}")