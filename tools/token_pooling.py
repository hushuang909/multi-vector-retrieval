import h5py
import numpy as np
import multiprocessing as mp
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from math import ceil



class ParallelTokenPooler:
    def __init__(self, pooling_factor=2, method='hierarchical', vector_dim=128, n_workers=None):
        """优化版并行Token Pooling处理器 (适用于归一化向量)"""
        self.pooling_factor = pooling_factor
        self.method = method
        self.vector_dim = vector_dim

        # 自动设置工作进程数
        self.n_workers = n_workers or mp.cpu_count()
        print(f"初始化并行池化处理器: {self.n_workers}个进程, 方法={method}, 因子={pooling_factor}")

        # 创建进程池
        self.pool = mp.Pool(processes=self.n_workers, initializer=self._init_worker,
                            initargs=(pooling_factor, method, vector_dim))

    @staticmethod
    def _init_worker(pool_factor, method, dim):
        """工作进程初始化函数 (针对归一化向量优化)"""
        # 每个工作进程有自己的池化器，避免序列化开销
        global worker_pooler
        worker_pooler = TokenPooler(pool_factor, method, dim)

    @staticmethod
    def _process_doc(doc_vectors):
        """处理单个文档的工作函数 (假设输入已归一化)"""
        global worker_pooler
        return worker_pooler.pool_tokens(doc_vectors)

    def process_batch(self, batch_vectors):
        """
        并行处理一批文档向量 (假设输入已归一化)

        Args:
            batch_vectors: 形状为 (batch_size, doc_length, vector_dim) 的numpy数组
        Returns:
            池化后的向量列表，每个元素是 (n_pooled_tokens, vector_dim)
        """
        # 准备输入数据 (避免序列化大对象)
        inputs = [doc for doc in batch_vectors]

        # 使用进程池并行处理
        results = list(tqdm(self.pool.imap(self._process_doc, inputs, chunksize=10),
                            total=len(batch_vectors), desc="池化文档"))

        return results

    def close(self):
        """关闭资源"""
        self.pool.close()
        self.pool.join()


class TokenPooler:
    def __init__(self, pooling_factor: int, method: str, vector_dim: int):
        """
        针对归一化向量优化的Token Pooling实现

        Args:
            pooling_factor: 压缩因子
            method: 池化方法
            vector_dim: 向量维度 (用于内存预分配)
        """
        self.pooling_factor = pooling_factor
        self.method = method
        self.vector_dim = vector_dim


        # KMeans优化配置 (使用余弦距离初始化)
        self.kmeans = MiniBatchKMeans(
            batch_size=512,
            init_size=3 * 512,
            n_init=1,
            compute_labels=True,
            random_state=0
        )

    def _sequential_pooling(self, vectors: np.ndarray) -> np.ndarray:
        """优化版顺序池化 (适用于归一化向量)"""
        n_tokens, dim = vectors.shape
        if n_tokens <= 1:
            return vectors

        chunk_size = self.pooling_factor
        num_chunks = ceil(n_tokens / chunk_size)

        # 使用预分配内存
        pooled = np.zeros((num_chunks, dim), dtype=np.float32)

        for i in range(num_chunks):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, n_tokens)
            chunk = vectors[start:end]
            pooled[i] = np.mean(chunk, axis=0)

        # 重新归一化池化后的向量 (可选)
        # pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled

    def _kmeans_pooling(self, vectors: np.ndarray) -> np.ndarray:
        """
        优化版K-Means池化 (针对归一化向量)

        对于归一化向量，余弦距离 = 1 - 点积
        我们可以使用MiniBatchKMeans的内置余弦距离支持
        """
        n_tokens, dim = vectors.shape
        if n_tokens <= 1:
            return vectors

        n_clusters = max(1, ceil(n_tokens / self.pooling_factor))
        if n_tokens <= n_clusters:
            return vectors

        # 使用归一化向量直接进行K-Means聚类 (使用余弦距离)
        # 注意: MiniBatchKMeans不直接支持余弦距离，但我们使用归一化向量时欧氏距离等价于余弦距离
        self.kmeans.n_clusters = n_clusters
        self.kmeans.fit(vectors)

        # 池化聚类结果
        pooled = np.zeros((n_clusters, dim), dtype=np.float32)
        counts = np.zeros(n_clusters, dtype=np.int32)

        # 使用聚类标签直接计算均值
        for i, label in enumerate(self.kmeans.labels_):
            pooled[label] += vectors[i]
            counts[label] += 1

        # 处理可能的空聚类
        for i in range(n_clusters):
            if counts[i] > 0:
                pooled[i] /= counts[i]
                # 重新归一化 (可选)
                # pooled[i] /= np.linalg.norm(pooled[i])
            else:
                # 使用聚类中心 (已经是归一化的)
                pooled[i] = self.kmeans.cluster_centers_[i]

        return pooled

    def _hierarchical_pooling(self, vectors: np.ndarray) -> np.ndarray:
        """
        Ward 层次化聚类池化（适用于已归一化向量）

        规则：
        - 目标簇数 K = ceil(n_tokens / pooling_factor)
        - 使用 Ward linkage（等价于最小化簇内 SSE），要求欧式距离
        - 每簇取均值，并重新 L2 normalize

        注意：
        - 如果 vectors 已经是 L2-normalized，那么 euclidean 与 cosine 单调对应：
            ||x-y||^2 = 2 - 2*cos(x,y)
          因此用 ward+euclidean 仍能得到“按角度相近”聚合的效果。
        """
        n_tokens, dim = vectors.shape
        # max_clusters = max(1, ceil(n_tokens / self.pooling_factor))
        max_clusters = max(1, int(n_tokens // self.pooling_factor))


        if n_tokens <= max_clusters:
            # 不需要压缩
            return vectors

        # 为了数值与性能折中：默认 float32 即可；若你非常在意稳定性可切 float64
        # 如果你想强制 float64，把下一行改成 np.float64
        vectors = np.asarray(vectors, dtype=np.float32, order="C")

        # 可选：确保输入确实归一化（如果上游已经保证，可删掉以节省时间）
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        vectors = vectors / norms

        # Ward linkage：直接传样本矩阵（默认 metric=euclidean）
        Z = linkage(vectors, method="ward")

        # 切成 max_clusters 个簇，标签是 1..K
        cluster_labels = fcluster(Z, t=max_clusters, criterion="maxclust")

        pooled_vectors = np.zeros((max_clusters, dim), dtype=vectors.dtype)

        # 对每个簇求均值并归一化
        for i in range(1, max_clusters + 1):
            idx = np.where(cluster_labels == i)[0]
            if idx.size == 0:
                # 理论上 maxclust 不应产生空簇，但防御一下：复制一个确定性的向量
                pooled_vectors[i - 1] = vectors[0]
                continue

            v = vectors[idx].mean(axis=0)
            n = np.linalg.norm(v)
            if n < 1e-12:
                pooled_vectors[i - 1] = vectors[0]
            else:
                pooled_vectors[i - 1] = v / n

        return pooled_vectors

    # def _hierarchical_pooling(self, vectors: np.ndarray) -> np.ndarray:
    #     """
    #     优化版层次聚类池化 (针对归一化向量)
    #
    #     修复了float64精度问题
    #     """
    #     n_tokens, dim = vectors.shape
    #     # max_clusters = max(1, ceil(n_tokens / self.pooling_factor))
    #     max_clusters = max(1, int(n_tokens // self.pooling_factor))
    #
    #     if n_tokens <= max_clusters:
    #         return vectors
    #
    #     # 确保向量是float64以避免精度问题
    #     if vectors.dtype != np.float64:
    #         vectors = vectors.astype(np.float64)
    #
    #     cosine_dist = pdist(vectors, metric='cosine')
    #
    #     # 2. 层次聚类
    #     z = linkage(cosine_dist, 'ward')
    #     cluster_labels = fcluster(z, max_clusters, criterion='maxclust')
    #
    #     pooled_vectors = np.zeros((max_clusters, dim))
    #     for i in range(1, max_clusters + 1):
    #         cluster_indices = np.where(cluster_labels == i)[0]
    #         pooled_vectors[i - 1] = np.mean(vectors[cluster_indices], axis=0)
    #         pooled_vectors[i - 1] /= np.linalg.norm(pooled_vectors[i - 1])
    #
    #     return pooled_vectors

    def pool_tokens(self, vectors: np.ndarray) -> np.ndarray:
        """处理单篇文档 (假设输入向量已归一化)"""
        if self.pooling_factor <= 1 or len(vectors) <= 1:
            return vectors

        # 选择池化方法
        if self.method == 'sequential':
            return self._sequential_pooling(vectors)
        elif self.method == 'kmeans':
            return self._kmeans_pooling(vectors)
        elif self.method == 'hierarchical':
            return self._hierarchical_pooling(vectors)
        else:
            raise ValueError(f"未知池化方法: {self.method}")


class DocProcessor:
    def __init__(self, input_path, output_path, pooling_factor=2, method='hierarchical',
                 batch_size=1000, vector_dim=128, n_workers=40):
        """HDF5处理流水线 (无临时文件版本)"""
        self.input_path = input_path
        self.output_path = output_path
        self.batch_size = batch_size
        self.vector_dim = vector_dim

        # 创建并行处理器 (针对归一化向量)
        self.pooler = ParallelTokenPooler(pooling_factor, method, vector_dim, n_workers=n_workers)

    def process(self):
        """处理整个HDF5文件 (无临时文件版本)"""

        with h5py.File(self.input_path, 'r') as h5_in:
            # 获取元数据和向量数据集
            meta_dset = h5_in['metadata']
            vectors_dset = h5_in['embeddings']

            # 统计文档总数
            total_docs = len(meta_dset)
            print(f"开始处理 {total_docs:,} 篇文档...")

            # 创建输出文件
            with h5py.File(self.output_path, 'w') as h5_out:
                # 创建输出数据集 (使用chunked存储)
                out_vectors = h5_out.create_dataset(
                    'embeddings',
                    shape=(0, self.vector_dim),
                    maxshape=(None, self.vector_dim),
                    chunks=(1000, self.vector_dim),
                    dtype='float32'
                )

                # 输出元数据类型
                meta_dtype = np.dtype([
                    ('passage_id', h5py.special_dtype(vlen=str)),
                    ('start', 'i8'),
                    ('end', 'i8')
                ])
                out_meta = h5_out.create_dataset(
                    'metadata',
                    shape=(total_docs,),
                    dtype=meta_dtype
                )

                # 分批处理文档
                total_vectors = 0
                doc_index = 0

                for batch_start in tqdm(range(0, total_docs, self.batch_size), desc="处理文档批次"):
                    # 获取当前批次
                    batch_end = min(batch_start + self.batch_size, total_docs)
                    batch_meta = meta_dset[batch_start:batch_end]

                    # 准备批次数据 (直接使用归一化向量)
                    batch_data = []
                    for meta in batch_meta:
                        start, end = meta['start'], meta['end']
                        doc_vectors = vectors_dset[start:end]
                        batch_data.append(doc_vectors)

                    # 使用并行池化处理
                    pooled_results = self.pooler.process_batch(batch_data)

                    # 计算本批次池化后的总向量数
                    batch_total_vectors = sum(len(doc) for doc in pooled_results)

                    # 扩展输出数据集
                    out_vectors.resize(total_vectors + batch_total_vectors, axis=0)

                    # 写入池化后的向量并更新元数据
                    current_position = total_vectors
                    for meta, doc_vectors in zip(batch_meta, pooled_results):
                        if len(doc_vectors) == 0:
                            continue

                        # 写入向量
                        doc_length = len(doc_vectors)
                        out_vectors[current_position:current_position + doc_length] = doc_vectors

                        # 更新元数据
                        out_meta[doc_index] = (
                            meta['passage_id'],
                            current_position,
                            current_position + doc_length
                        )

                        current_position += doc_length
                        doc_index += 1

                    total_vectors = current_position

                    # 立即刷盘确保数据完整
                    h5_out.flush()

                    # 释放内存
                    del batch_data, pooled_results


        # 清理资源
        self.pooler.close()


class QueryProcessor:
    def __init__(self, input_path, output_path, pooling_factor=2, method='hierarchical',
                 batch_size=1000, vector_dim=128, n_workers=40):
        """查询处理流水线 (直接处理NumPy数组)"""
        self.input_path = input_path
        self.output_path = output_path
        self.batch_size = batch_size
        self.vector_dim = vector_dim
        self.pooling_factor = pooling_factor

        # 创建并行处理器 (针对归一化向量)
        self.pooler = ParallelTokenPooler(pooling_factor, method, vector_dim, n_workers=n_workers)

    def process(self):
        """处理整个NumPy文件"""

        # 加载查询向量
        print(f"从 {self.input_path} 加载查询向量...")
        query_vectors = np.load(self.input_path)

        # 验证输入形状
        if query_vectors.ndim != 3:
            raise ValueError(f"输入数组应为3维 (queries×tokens×dim), 实际维度: {query_vectors.ndim}")

        num_queries, num_tokens, dim = query_vectors.shape

        print(f"已加载 {num_queries:,} 条查询, 每条查询 {num_tokens} 个token, 维度 {dim}")

        # 计算池化后的token数量
        num_pooled_tokens = ceil(num_tokens / self.pooling_factor)
        print(f"池化后每条查询将有 {num_pooled_tokens} 个token")

        # 预分配输出数组
        pooled_queries = np.empty((num_queries, num_pooled_tokens, dim), dtype=np.float32)

        # 分批处理查询
        print("开始处理查询...")
        for start_idx in tqdm(range(0, num_queries, self.batch_size), desc="批处理"):
            end_idx = min(start_idx + self.batch_size, num_queries)
            batch = query_vectors[start_idx:end_idx]

            # 使用并行池化处理
            batch_results = self.pooler.process_batch(batch)

            # 将结果存入输出数组
            for i, (query_idx, result) in enumerate(zip(range(start_idx, end_idx), batch_results)):
                pooled_queries[query_idx, :num_pooled_tokens] = result[:num_pooled_tokens]

            # 释放内存
            del batch, batch_results

        # 保存结果
        print(f"保存池化后的查询到 {self.output_path}")
        np.save(self.output_path, pooled_queries)

        # 清理资源
        self.pooler.close()



# 使用示例
if __name__ == "__main__":
    # 配置参数
    config = {
        'input_path': '/home/hushuang/ir/embeddings/hierarchical_clustering_0422/colbert-3000/passages_embeddings_NoSymbols.h5',
        'output_path': '/home/hushuang/ir/embeddings/hierarchical_clustering_0422/colbert-3000/passages_embeddings_NoSymbols_pooling_4_hierarchical.h5',
        'pooling_factor': 4,  # 推荐2-4之间
        'method': 'hierarchical',  # 论文中表现最好的方法
        'batch_size': 3000,  # 根据内存调整 (250G内存可设2000-5000)
        'vector_dim': 128,  # 根据数据设置
        'n_workers': 40,
    }

    # 创建并运行处理器
    print("开始处理...")
    processor = DocProcessor(**config)
    processor.process()
    print("处理完成!")

    # config = {
    #     'input_path': '/home/hushuang/ir/msmarco/queries_dev.npy',  # 输入npy文件路径
    #     'output_path': '/home/hushuang/ir/msmarco/queries_dev_pooling_4.npy',  # 输出npy文件路径
    #     'pooling_factor': 4,  # 推荐2-4之间
    #     'method': 'hierarchical',  # 论文中表现最好的方法
    #     'batch_size': 1000,  # 每批处理的查询数量（根据内存调整）
    #     'vector_dim': 128,  # 向量维度
    #     'n_workers': 40,    # 并行工作进程数
    # }
    #
    # print("开始处理查询...")
    # processor = QueryProcessor(**config)
    # processor.process()
    # print("查询处理完成!")

