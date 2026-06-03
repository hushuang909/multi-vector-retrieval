import numpy as np
from tqdm import tqdm



class RFFGenerator:
    """自定义的RFF转换器"""
    def __init__(self, gamma, input_dim, D):
        self.gamma = gamma
        self.input_dim = input_dim
        self.D = D

        # 固定随机种子保证可重复性
        np.random.seed(5)
        self.w = np.random.normal(
            0,
            np.sqrt(2 * self.gamma),
            (self.D, self.input_dim)
        )
        self.b = np.random.uniform(-np.pi, np.pi, self.D)

    def transform(self, x):
        """转换方法"""
        projections = np.dot(x, self.w.T) + self.b
        return np.sqrt(2.0 / self.D) * np.cos(projections)


######################
# Query处理部分 #
######################

def process_queries(npz_path, output_path, rff_generator):
    """处理查询嵌入"""

    data = np.load(npz_path, allow_pickle=True)
    query_embeddings = [data[key] for key in data.files]

    # 预分配结果数组
    sample = rff_generator.transform(np.zeros(128))
    output_dim = sample.shape[-1]
    results = np.zeros((len(query_embeddings), output_dim), dtype=np.float32)

    with tqdm(total=len(query_embeddings), desc="处理查询") as pbar:
        for i, q_emb in enumerate(query_embeddings):
            transformed = rff_generator.transform(q_emb)
            results[i] = transformed.sum(axis=0)
            pbar.update(1)

    np.save(output_path, results)
    print(f"成功保存查询编码到 {output_path}")


if __name__ == "__main__":
    # 初始化参数
    GAMMA = 3.5  # 根据实际需求设置
    D = 10000  # 输出维度

    # 初始化RFF生成器
    rff_gen = RFFGenerator(gamma=GAMMA, input_dim=128, D=D)

    # 处理查询
    process_queries(
        npz_path="/home/hushuang/ir/msmarco/queries_dev_true_length-2.npz",
        output_path="/data1/hushuang/random_fourier_features/queries_rff_gamma=3.5_D=10000.npy",
        rff_generator=rff_gen
    )