import numpy as np
import h5py
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt


def prepare_files(passage_embeddings_h5_path, query_list_path, output_path, nrows):
    # 从qurel文件中读取query-passage对
    df = pd.read_csv(query_list_path, sep='\t', nrows=nrows, header=None, skiprows=1)
    passage_list = df[1].tolist()
    passage_list = [str(id) for id in passage_list]
    embs = []
    # index = []
    with h5py.File(passage_embeddings_h5_path, 'r') as h5:
        metadata = h5['metadata'][:]
        embeddings = h5['embeddings']
        passage_id = [s.decode('utf-8') for s in metadata['passage_id']]

        mask = np.isin(passage_id, passage_list)
        match_rows = metadata[mask]


        for row in match_rows:
            start = row['start']
            end = row['end']
            embs.append(embeddings[start:end])
            # index.append(str(end - start))

    np.savez(output_path, *embs)
    # with open('/home/hushuang/ir/msmarco/qrels/passages_length.txt', 'w') as f:
    #     f.write('\n'.join(index))


def random_features(query_emb, passage_emb, sigma):
    similarity = np.dot(query_emb, passage_emb.T)
    max_indices = np.argmax(similarity, axis=1)

    scores = []

    for i in range(len(query_emb)):
        diff = np.sum((query_emb[i] - passage_emb) ** 2, axis=1)
        # distance_all = np.sum(np.exp(-diff / sigma))
        diff_m = np.sum((query_emb[i] - passage_emb[max_indices[i]]) ** 2)
        # distance_m = np.exp(-diff_m / sigma)

        log_distance_all = np.logaddexp.reduce(-diff / sigma)
        log_distance_m = -diff_m / sigma
        score_i = np.exp(log_distance_all - log_distance_m)

        # epsilon = 1e-12
        # scores_i = distance_all / (distance_m + epsilon)
        scores.append(score_i)

    score = np.mean(scores)

    return score


if __name__ == '__main__':
    nrows = 500
    passage_embeddings_file = "/home/hushuang/ir/msmarco/passages_embeddings.h5"
    passage_embeddings_sample_500_file = "/home/hushuang/ir/msmarco/qrels/passages_embeddings_sample_500_NoSymbols_TrueLength-2.npz"
    passage_id_list = "/home/hushuang/ir/msmarco/qrels/dev_deduplicated.tsv"
    query_emb_file = "/home/hushuang/ir/msmarco/queries_dev_true_length-2.npz"

    # prepare_files(passage_embeddings_file, passage_id_list, passage_embeddings_sample_500_file, nrows)
    query_emb = np.load(query_emb_file)
    # print(query_emb.shape, query_emb.size)
    passage_embeddings = np.load(passage_embeddings_sample_500_file)
    # # 查看npz文件内容是否正确
    # for key in passage_embeddings.files:
    #     emb = passage_embeddings[key]
    #     print(f"Array {key} shape: {emb.shape}")


    # sigma = np.arange(0.0001, 0.01, 0.0001)
    # sigma = np.arange(0.001, 0.01, 0.001)
    sigma = np.arange(0.01, 0.2, 0.01)
    scores = []
    for s in sigma:
        score = 0
        for i in range(nrows):
            score += random_features(query_emb=query_emb[query_emb.files[i]], passage_emb=passage_embeddings[passage_embeddings.files[i]], sigma=s)
        score /= nrows
        scores.append(score)
        # print(f"sigma:{s:.4f}  Score: {score:.4f}")

    plt.plot(sigma, scores, marker='o', linestyle='-', color='green', label='all_query-passage')
    plt.xlabel('sigma')
    plt.ylabel('scores')
    # plt.title('自定义折线图')
    plt.grid(True)
    plt.legend()

    # 显示并保存
    plt.savefig('/home/hushuang/ir/msmarco/sigma-score_qp_all_wrong.png')
    plt.show()

    # i = 454
    # # sigma = np.arange(0.001, 0.01, 0.001)
    # sigma = np.arange(0.01, 0.2, 0.01)
    # scores = []
    # for s in sigma:
    #     score = random_features(query_emb=query_emb[i], passage_emb=passage_embeddings[passage_embeddings.files[i]], sigma=s)
    #     scores.append(score)
    #     # print(f"sigma:{s:.4f}  Score: {score:.4f}")
    #
    # plt.plot(sigma, scores, marker='o', linestyle='-', color='green', label='the 454_query-passage')
    # plt.xlabel('sigma')
    # plt.ylabel('scores')
    # # plt.title('自定义折线图')
    # plt.grid(True)
    # plt.legend()
    #
    # # 显示并保存
    # plt.savefig('/home/hushuang/ir/msmarco/sigma-score_qp454(0.01-0.2)_wrong.png')
    # plt.show()
















