#加入了覆盖率，召回率，多样性指标
from absl import flags, app  # 引入Abseil库，用于定义命令行标志和应用程序入口
from time import time  # 用于计算训练时间
from tensorflow.keras.optimizers import Adam  # 引入Adam优化器
import os
import sys
import os
# 获取当前脚本所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（上一级目录）
project_root = os.path.dirname(current_dir)
# 将项目根目录添加到Python路径
if project_root not in sys.path:
    sys.path.append(project_root)
# 引入推荐系统模型和数据集
from core.models.matching import LSME  # 从core库引入LSME模型

from core.evaluator.assessment import eval_pos_neg  # 引入评估函数

FLAGS = flags.FLAGS  # 获取标志实例，用于命令行传参

# 设置TensorFlow的环境变量，减少GPU日志
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
#C:\Users\Lenovo\Desktop\LSME
from data.datasets import movielens as ml

flags.DEFINE_string("file_path", "C:/Users/花落去，似人间/Desktop/LSME/data/ml-1m/ratings.dat", "file path.")  # 数据文件路径
flags.DEFINE_string("train_path", "C:/Users/花落去，似人间/Desktop/LSME/data/ml-1m/ml_seq_train.txt",
                    "train path. If set to None, the program will split the dataset.")  # 训练数据路径
flags.DEFINE_string("val_path", "C:/Users/花落去，似人间/Desktop/LSME/data/ml-1m/ml_seq_val.txt", "val path.")  # 验证数据路径
flags.DEFINE_string("test_path", "C:/Users/花落去，似人间/Desktop/LSME/data/ml-1m/ml_seq_test.txt", "test path.")  # 测试数据路径
flags.DEFINE_string("meta_path", "C:/Users/花落去，似人间/Desktop/LSME/data/ml-1m/ml_seq_meta.txt", "meta path.")  # 元数据路径

flags.DEFINE_integer("embed_dim", 64, "The size of embedding dimension.")  # 嵌入向量的维度
flags.DEFINE_float("embed_reg", 0.0, "The value of embedding regularization.")  # 嵌入正则化系数
flags.DEFINE_integer("blocks", 3, "The Number of blocks.")  # Transformer网络中的块数
flags.DEFINE_integer("num_heads", 2, "The Number of attention heads.")  # Transformer中的注意力头数
flags.DEFINE_integer("ffn_hidden_unit", 256, "Number of hidden unit in FFN.")  # 前馈网络中隐藏单元的数量
flags.DEFINE_float("dnn_dropout", 0.2, "Float between 0 and 1. Dropout of user and item MLP layer.")  # Dropout比例
flags.DEFINE_float("layer_norm_eps", 1e-6, "Small float added to variance to avoid dividing by zero.")  # 防止除以零的epsilon值
flags.DEFINE_boolean("use_l2norm", False,
                     "Whether user embedding, item embedding should be normalized or not.")  # 是否使用L2范数归一化
flags.DEFINE_string("loss_name", "binary_cross_entropy_loss", "Loss Name.")  # 损失函数名称
flags.DEFINE_float("gamma", 0.5,
                   "If hinge_loss is selected as the loss function, you can specify the margin.")  # 如果使用hinge loss，指定边距
flags.DEFINE_float("learning_rate", 0.001, "Learning rate.")  # 学习率
flags.DEFINE_integer("neg_num", 16, "The number of negative sample for each positive sample.")  # 每个正样本的负样本数量
flags.DEFINE_integer("seq_len", 100, "The length of user's behavior sequence.")  # 用户行为序列的长度
flags.DEFINE_integer("epochs", 50, "train steps.")  # 训练的迭代次数
flags.DEFINE_integer("batch_size", 512, "Batch Size.")  # 批处理大小
flags.DEFINE_integer("test_neg_num", 100, "The number of test negative samples.")  # 测试时的负样本数量
flags.DEFINE_integer("k", 10, "recall k items at test stage.")  # 在测试阶段召回的前K个项目


def main(argv):
    # 1. 数据分割，如果没有指定训练路径，则从原始数据文件中分割数据
    if FLAGS.train_path == "None":
        train_path, val_path, test_path, meta_path = ml.split_seq_data(file_path=FLAGS.file_path)
    else:
        train_path, val_path, test_path, meta_path = FLAGS.train_path, FLAGS.val_path, FLAGS.test_path, FLAGS.meta_path

    # 读取元数据，获取最大项目编号
    with open(meta_path) as f:
        _, max_item_num = [int(x) for x in f.readline().strip('\n').split('\t')]

    # 2. 加载训练、验证和测试数据
    train_data = ml.load_seq_data(train_path, "train", FLAGS.seq_len, FLAGS.neg_num, max_item_num)
    val_data = ml.load_seq_data(val_path, "val", FLAGS.seq_len, FLAGS.neg_num, max_item_num)
    test_data = ml.load_seq_data(test_path, "test", FLAGS.seq_len, FLAGS.test_neg_num, max_item_num)

    # 3. 设置模型超参数
    model_params = {
        'item_num': max_item_num + 1,  # 项目数量
        'embed_dim': FLAGS.embed_dim,  # 嵌入维度
        'seq_len': FLAGS.seq_len,  # 序列长度
        'blocks': FLAGS.blocks,  # 块数
        'num_heads': FLAGS.num_heads,  # 注意力头数
        'ffn_hidden_unit': FLAGS.ffn_hidden_unit,  # FFN隐藏单元
        'dnn_dropout': FLAGS.dnn_dropout,  # Dropout比例
        'use_l2norm': FLAGS.use_l2norm,  # 是否使用L2归一化
        'loss_name': FLAGS.loss_name,  # 损失函数名称
        'gamma': FLAGS.gamma,  # 损失函数的参数
        'embed_reg': FLAGS.embed_reg  # 嵌入正则化
    }

    # 4. 创建LSME模型并编译
    model = LSME(**model_params)
    model.compile(optimizer=Adam(learning_rate=FLAGS.learning_rate))

    # 5. 训练模型并评估
    for epoch in range(1, FLAGS.epochs + 1):
        t1 = time()  # 记录训练开始时间
        model.fit(
            x=train_data,  # 训练数据
            epochs=1,  # 训练1个周期
            validation_data=val_data,  # 验证数据
            batch_size=FLAGS.batch_size  # 批处理大小
        )
        t2 = time()  # 记录训练结束时间

        # 获取物品嵌入（从模型层）
        item_embeddings = model.item_embedding.embeddings.numpy()
        print(f"Item embeddings shape: {item_embeddings.shape}")  # 应该是 (num_items, embed_dim)

        # 修改评估调用
        metrics = eval_pos_neg(
            model=model,
            test_data=test_data,
            metric_names=['hr', 'mrr', 'ndcg', 'recall', 'coverage', 'diversity'],
            k=FLAGS.k,
            batch_size=FLAGS.batch_size,
            item_embeddings=item_embeddings,
            item_num=max_item_num + 1  # Use the same item_num as used in model_params
        )
        # 修改输出格式
        print('Iteration %d Fit [%.1f s], Evaluate [%.1f s]: '
              'HR = %.4f, Recall = %.4f, Coverage = %.4f, Diversity = %.4f, MRR = %.4f, NDCG = %.4f'
              % (epoch, t2 - t1, time() - t2,
                 metrics['hr'], metrics['recall'],
                 metrics['coverage'], metrics['diversity'],
                 metrics['mrr'], metrics['ndcg']))
        # # 评估模型在测试集上的性能
        # eval_dict = eval_pos_neg(model, test_data, ['hr', 'mrr', 'ndcg'], FLAGS.k, FLAGS.batch_size)
        # print('Iteration %d Fit [%.1f s], Evaluate [%.1f s]: HR = %.4f, MRR = %.4f, NDCG = %.4f'
        #       % (epoch, t2 - t1, time() - t2, eval_dict['hr'], eval_dict['mrr'], eval_dict['ndcg']))


# 程序入口
if __name__ == '__main__':
    app.run(main)  # 启动程序
