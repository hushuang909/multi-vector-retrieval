import numpy as np
import h5py
import logging
from multiprocessing import Pool, cpu_count
from functools import partial
from typing import List
import tqdm

logging.basicConfig(level=logging.INFO)


def simhash(vec: np.ndarray, hash_vectors: np.ndarray) -> int:
    """SimHash生成簇标识"""
    projections = np.dot(vec, hash_vectors.T) > 0
    return int(''.join(projections.astype(int).astype(str)), 2)


def random_projection_matrix(input_dim: int, output_dim: int) -> np.ndarray:
    """生成±1的随机投影矩阵"""
    return np.random.choice([-1, 1], size=(output_dim, input_dim)) / np.sqrt(output_dim)


class FDEGenerator:
    def __init__(self, B: int, d_proj: int, R_reps: int, use_simhash: bool = True):
        self.B = B
        self.d_proj = d_proj
        self.R_reps = R_reps
        self.use_simhash = use_simhash
        self.hash_vectors_list = []
        self.projection_matrices = []
        self.initialized = False
        self.d = None

    def initialize_parameters(self, d: int):
        if self.initialized:
            return
        self.d = d
        np.random.seed(42)  # 确保可复现性

        for _ in range(self.R_reps):
            if self.use_simhash:
                k_sim = int(np.log2(self.B))
                self.hash_vectors_list.append(np.random.randn(k_sim, self.d))
            else:
                self.hash_vectors_list.append(None)
            self.projection_matrices.append(random_projection_matrix(self.d, self.d_proj))
        self.initialized = True

    def generate_query_fde(self, q: List[np.ndarray]) -> np.ndarray:
        if not self.initialized:
            raise RuntimeError("Generator not initialized")

        q_array = np.array(q)
        fde = np.zeros((self.R_reps, self.B, self.d_proj))

        for i in range(self.R_reps):
            # 向量化计算簇分配
            hashes = np.array([simhash(vec, self.hash_vectors_list[i]) for vec in q_array])
            clusters = hashes % self.B

            # 计算簇和
            cluster_sums = np.zeros((self.B, self.d))
            for cluster in np.unique(clusters):
                mask = (clusters == cluster)
                cluster_sums[cluster] = q_array[mask].sum(axis=0)

            # 投影
            fde[i] = np.dot(cluster_sums, self.projection_matrices[i].T)

        return fde.reshape(-1).astype('float32')

    def generate_passage_fde(self, p: List[np.ndarray]) -> np.ndarray:
        if not self.initialized:
            raise RuntimeError("Generator not initialized")

        p_array = np.array(p)
        fde = np.zeros((self.R_reps, self.B, self.d_proj))

        for i in range(self.R_reps):
            # 向量化计算簇分配
            hashes = np.array([simhash(vec, self.hash_vectors_list[i]) for vec in p_array])
            clusters = hashes % self.B
            unique_clusters = np.unique(clusters)

            # 计算簇均值
            cluster_means = np.zeros((self.B, self.d))
            for cluster in unique_clusters:
                mask = (clusters == cluster)
                cluster_means[cluster] = p_array[mask].mean(axis=0)

            # 处理空簇
            empty_clusters = set(range(self.B)) - set(unique_clusters)
            if empty_clusters:
                # 预计算所有存在的簇的二进制表示
                existing_bin = [bin(c)[2:].zfill(int(np.log2(self.B))) for c in unique_clusters]

                for c in empty_clusters:
                    # 寻找最近邻簇
                    target_bin = bin(c)[2:].zfill(int(np.log2(self.B)))
                    distances = [sum(1 for a, b in zip(target_bin, b_str) if a != b) for b_str in existing_bin]
                    nearest = unique_clusters[np.argmin(distances)]
                    cluster_means[c] = cluster_means[nearest]

            # 投影
            fde[i] = np.dot(cluster_means, self.projection_matrices[i].T)

        return fde.reshape(-1).astype('float32')


def process_queries(query_info, params):
    query_idx, query_vectors = query_info  # 正确解包参数
    try:
        # 重建生成器时需要深拷贝参数
        fde_gen = FDEGenerator(
            B=params['B'],
            d_proj=params['d_proj'],
            R_reps=params['R_reps']
        )
        # 需要将numpy数组转换为list保证序列化
        # fde_gen.hash_vectors_list = [np.array(h) for h in params['hash_vectors_list']]
        # fde_gen.projection_matrices = [np.array(p) for p in params['projection_matrices']]
        fde_gen.hash_vectors_list = params['hash_vectors_list']
        fde_gen.projection_matrices = params['projection_matrices']
        fde_gen.d = params['d']
        fde_gen.initialized = True

        return query_idx, fde_gen.generate_query_fde(query_vectors)
    except Exception as e:
        logging.error(f"Error processing query {query_idx}: {str(e)}")
        return query_idx, None


def process_passages(passage_info, params):
    passage_id, start, end = passage_info
    try:
        with h5py.File(params['h5_path'], 'r') as h5_file:
            vectors = h5_file['embeddings'][start:end]
        # 重建生成器
        fde_gen = FDEGenerator(
            B=params['B'],
            d_proj=params['d_proj'],
            R_reps=params['R_reps']
        )
        fde_gen.hash_vectors_list = params['hash_vectors_list']
        fde_gen.projection_matrices = params['projection_matrices']
        fde_gen.d = params['d']
        fde_gen.initialized = True

        return passage_id, fde_gen.generate_passage_fde(vectors.tolist())
    except Exception as e:
        logging.error(f"Error processing passage {passage_id}: {str(e)}")
        return passage_id, None


def main():
    # 参数配置
    config = {
        'B': 8,
        'd_proj': 8,
        'R_reps': 20,
        'h5_path': '/home/hushuang/ir/msmarco/passages_embeddings.h5',
        'query_path': '/home/hushuang/ir/msmarco/queries_dev.npy',
        'output_query': '/home/hushuang/ir/msmarco/query_dev_fdes_1280.h5',
        'output_passage': '/home/hushuang/ir/msmarco/passage_fdes_1280_new_chunks.h5'
    }

    # 初始化生成器并获取参数
    fde_gen = FDEGenerator(B=config['B'], d_proj=config['d_proj'], R_reps=config['R_reps'])

    # 处理查询
    logging.info("Processing queries...")
    queries = np.load(config['query_path'])
    sample_vector = queries[0][0]
    fde_gen.initialize_parameters(d=len(sample_vector))

    query_params = {
                'B': config['B'],
                'd_proj': config['d_proj'],
                'R_reps': config['R_reps'],
                'd': fde_gen.d,
                'hash_vectors_list': fde_gen.hash_vectors_list,
                'projection_matrices': fde_gen.projection_matrices
            }
    processor_q = partial(process_queries, params=query_params)

    # 并行处理查询
    with Pool(cpu_count()) as pool:
        # 生成参数列表时直接包含所有参数
        tasks_q = [(i, q.tolist()) for i, q in enumerate(queries)]

        results = list(tqdm.tqdm(
            pool.imap(processor_q, tasks_q),
            total=len(tasks_q)
        ))

    # 保存查询结果
    with h5py.File(config['output_query'], 'w') as h5f:
        fde_dim = config['R_reps'] * config['B'] * config['d_proj']
        dset = h5f.create_dataset('fdes', shape=(len(queries), fde_dim), dtype='float32')
        for idx, fde in results:
            if fde is not None:
                dset[idx] = fde

    # 处理文档
    logging.info("Processing passages...")
    # 配置文档处理参数
    passage_params = {
        'B': config['B'],
        'd_proj': config['d_proj'],
        'R_reps': config['R_reps'],
        'd': fde_gen.d,
        'h5_path': config['h5_path'],
        'hash_vectors_list': fde_gen.hash_vectors_list,
        'projection_matrices': fde_gen.projection_matrices
    }

    processor_p = partial(process_passages, params=passage_params)

    with h5py.File(config['h5_path'], 'r') as h5f:
        metadata = h5f['metadata'][:]
        total_passages = len(metadata)

    # 创建输出文件
    with h5py.File(config['output_passage'], 'w') as h5f:
        fde_dim = config['R_reps'] * config['B'] * config['d_proj']
        dset = h5f.create_dataset('fdes', shape=(total_passages, fde_dim),
                                  dtype='float32', chunks=(200, 1280), compression='gzip', compression_opts=1)
        meta_dtype = np.dtype([('passage_id', h5py.special_dtype(vlen=str))])
        meta_dset = h5f.create_dataset('metadata', shape=(total_passages,), dtype=meta_dtype)

        # 分批处理文档
        chunk_size = 20000
        for chunk_start in tqdm.tqdm(range(0, total_passages, chunk_size)):
            chunk_end = min(chunk_start + chunk_size, total_passages)
            chunk_meta = metadata[chunk_start:chunk_end]

            with Pool(cpu_count()) as pool:
                tasks_p = [m.tolist() for m in chunk_meta]
                results = list(pool.imap(processor_p, tasks_p, chunksize=100))

                # results = pool.map(processor_p, tasks_p)

                # tasks = [(m.tolist(), passage_params) for m in chunk_meta]
                # results = pool.map(process_passages, tasks, chunk_size=100)

            # 写入结果
            fde_buffer = np.zeros((len(results), fde_dim), dtype='float32')
            meta_buffer = []

            for idx, (pid, fde) in enumerate(results):
                if fde is not None:
                    fde_buffer[idx] = fde
                    meta_buffer.append((pid,))

            dset[chunk_start:chunk_end] = fde_buffer
            meta_dset[chunk_start:chunk_end] = np.array(meta_buffer, dtype=meta_dtype)


if __name__ == "__main__":
    main()