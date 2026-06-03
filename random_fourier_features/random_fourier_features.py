import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt


def rbf(query_emb, passage_emb, gamma=20):
    # 计算每个向量的范数平方
    q_sq = np.sum(query_emb ** 2, axis=1, keepdims=True)  # shape (m,1)
    p_sq = np.sum(passage_emb ** 2, axis=1, keepdims=True).T  # shape (1,n)

    dot_product = np.dot(query_emb, passage_emb.T)  # m x n
    dists = q_sq + p_sq - 2 * dot_product  # 正确计算欧氏距离平方
    z = np.exp(-gamma * dists)
    return z

#只有cos形式的rff映射
class RFFGenerator:
    def __init__(self, gamma, input_dim=128):
        self.gamma = gamma
        self.input_dim = input_dim
        self.w = None
        self.b = None

    def init_params(self, D):
        """一次性生成共享的随机参数"""
        np.random.seed(5)
        self.w = np.random.normal(0, np.sqrt(2 * self.gamma), (D, self.input_dim))
        self.b = np.random.uniform(-np.pi, np.pi, D)

    def transform(self, x):
        """转换输入矩阵"""
        projections = np.dot(x, self.w.T) + self.b
        return np.sqrt(2.0 / self.w.shape[0]) * np.cos(projections)

# # 同时有cos sin形式的rff映射
# class RFFGenerator:
#     def __init__(self, gamma, input_dim=128):
#         self.gamma = gamma
#         self.input_dim = input_dim
#         self.w = None
#         self.b = None
#
#     def init_params(self, D):
#         """一次性生成共享的随机参数"""
#         np.random.seed(5)
#         # 生成D个随机投影方向
#         self.w = np.random.normal(0, np.sqrt(2 * self.gamma), (D, self.input_dim))
#         # 生成D个相位偏移
#         self.b = np.random.uniform(-np.pi, np.pi, D)
#
#     def transform(self, x):
#         """转换输入矩阵，同时包含cos和sin特征"""
#         # 计算投影值 (n_samples, D)
#         projections = np.dot(x, self.w.T) + self.b
#
#         # 同时计算cos和sin部分
#         cos_features = np.cos(projections)
#         sin_features = np.sin(projections)
#
#         # 合并特征并应用缩放
#         combined_features = np.hstack([cos_features, sin_features])
#         scale = np.sqrt(1.0 / self.w.shape[0])  # 缩放因子调整为 1/sqrt(D)
#
#         return scale * combined_features


def main():
    # 参数设置
    gamma = np.arange(1, 20, 1)
    D_values = np.arange(1000, 11000, 1000)

    # 生成数据
    passage_embeddings_sample_500_file = "/home/hushuang/ir/msmarco/qrels/passages_embeddings_sample_500_NoSymbols_TrueLength-2.npz"
    query_emb_file = "/home/hushuang/ir/msmarco/queries_dev_true_length-2.npz"

    query_emb = np.load(query_emb_file)
    passage_embeddings = np.load(passage_embeddings_sample_500_file)


    for g in gamma:
        rff_gen = RFFGenerator(gamma=g)
        plt.figure(figsize=(20, 8))
        plt.suptitle(f'Scatter Plots for gamma = {g}', fontsize=16)
        for idx, di in enumerate(D_values, 1):
            rff_gen.init_params(di)  # 为每个D值初始化参数

            score_rbf = np.array([])
            score_rrf = np.array([])

            for i in range(30):
                x = query_emb[query_emb.files[i]]
                y = passage_embeddings[passage_embeddings.files[i]]

                # 计算真实RBF得分
                score_rbf_i = rbf(x, y, g).flatten()

                # 计算RFF近似得分
                rff_x = rff_gen.transform(x)
                rff_y = rff_gen.transform(y)
                score_rrf_i = np.dot(rff_x, rff_y.T).flatten()

                score_rbf = np.concatenate((score_rbf, score_rbf_i))
                score_rrf = np.concatenate((score_rrf, score_rrf_i))


            plt.subplot(2, 5, idx)
            plt.scatter(score_rbf, score_rrf, alpha=0.6)
            plt.title(f'D = {di}')
            plt.xlabel('score_rbf')
            plt.ylabel('score_rff')

        # 调整布局并保存
        plt.tight_layout(rect=[0, 0, 1, 0.96])  # 调整顶部空间
        plt.savefig(f'/home/hushuang/ir/msmarco/random fourier features/gamma_{g}.png')
        plt.close()  # 关闭当前图形，避免内存泄漏


if __name__ == '__main__':
    main()