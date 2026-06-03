import numpy as np
import h5py
from tqdm import tqdm
import torch



def rff_init(gamma, input_dim, D):
    # 固定随机种子保证可重复性
    np.random.seed(5)
    w = np.random.normal(
        0,
        np.sqrt(2 * gamma),
        (D, input_dim)
    )
    b = np.random.uniform(-np.pi, np.pi, D)

    return w, b


def transform(x, w, b, D):
    x_torch = torch.from_numpy(x).float()
    w_torch = torch.from_numpy(w).float()
    b_torch = torch.from_numpy(b).float()

    print('数据送达且转换完成，准备torch.mm运算')

    with torch.no_grad():
        projections = torch.mm(x_torch, w_torch.T) + b_torch  # mm表示矩阵乘法
        print('完成torch.mm运算，准备cos计算')
        result = torch.sqrt(torch.tensor(2.0 / D)) * torch.cos(projections)
        print('完成cos计算')

    # print('数据已送达，准备dot计算')
    # projections = np.dot(x, w.T) + b  # 多线程BLAS加速
    # print('完成dot计算，准备cos计算')
    # result = ne.evaluate("sqrt(2.0 / D) * cos(projections)", local_dict={'D': D, 'projections': projections})
    # print('完成cos计算')

    return result


# def transform(x, w, b, D):
#     """转换方法"""
#     projections = np.dot(x, w.T) + b
#     print('完成dot计算')
#     result = np.sqrt(2.0 / D) * np.cos(projections)
#     print('完成余弦计算')
#
#     return result



def process_passages(input_path, output_path, D, gamma, input_dim, chunk_size=10000):

    w, b = rff_init(gamma=gamma, input_dim=input_dim, D=D)

    """主处理函数"""
    # 加载元数据
    try:
        with h5py.File(input_path, 'r') as f_in:
            meta_dset = f_in['metadata']
            all_meta = meta_dset[:]
    except Exception as e:
        raise ValueError(f"加载元数据失败: {str(e)}")

    total_len = len(all_meta)


    with h5py.File(output_path, 'w') as f_out:
        dset = f_out.create_dataset('rffs', shape=(total_len, D),
                                  dtype='float32', chunks=(200, D), compression='gzip', compression_opts=1)
        meta_dtype = np.dtype([('passage_id', h5py.special_dtype(vlen=str))])
        meta_dset = f_out.create_dataset('metadata', shape=(total_len,), dtype=meta_dtype)

        for chunk_start in tqdm(range(0, total_len, chunk_size), desc='处理文档块'):
            chunk_end = min(chunk_start + chunk_size, total_len)
            chunk_meta = all_meta[chunk_start:chunk_end]
            chunk_start_idx = chunk_meta[0]['start']
            chunk_end_idx = chunk_meta[-1]['end']

            with h5py.File(input_path, 'r') as f:
                emb_dset = f['embeddings']
                print('\n准备读取文档块')
                vectors = emb_dset[chunk_start_idx: chunk_end_idx]
                print('已读取文档块')
                transformed = transform(vectors, w=w, b=b, D=D).numpy()
                print('完成文档块计算')

            chunk_results = []
            chunk_id = []

            for c_meta in chunk_meta:
                passage_id = c_meta['passage_id']
                start = c_meta['start'] - chunk_start_idx
                end = c_meta['end'] - chunk_start_idx

                result = transformed[start+2 : end].sum(axis=0)
                chunk_results.append(result)
                chunk_id.append(passage_id)


            # 写入结果
            rff_buffer = np.zeros((len(chunk_meta), D), dtype='float32')
            meta_buffer = []

            print('准备数据转换')
            for idx, (pid, fde) in enumerate(zip(chunk_id, chunk_results)):
                if fde is not None:
                    rff_buffer[idx] = fde
                    meta_buffer.append((pid,))
            print('完成数据转换')

            print('准备写入数据块')
            dset[chunk_start:chunk_end] = rff_buffer
            meta_dset[chunk_start:chunk_end] = np.array(meta_buffer, dtype=meta_dtype)
            print('完成数据块写入')


    print(f"成功保存文档编码到 {output_path}")



if __name__ == "__main__":
    # 初始化参数
    GAMMA = 3.5  # 根据实际需求设置
    D = 10000  # 输出维度
    input_dim = 128


    # 处理段落 (使用参数传递而非对象)
    process_passages(
        input_path="/home/hushuang/ir/msmarco/passages_embeddings_NoSymbols.h5",
        output_path="/data1/hushuang/random_fourier_features/passages_rff_gamma=3.5_D=10000.h5",
        gamma = GAMMA,
        D=D,
        input_dim = input_dim,
        chunk_size=20000
    )