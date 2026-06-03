import pandas as pd
import json

def clean_dataset_msmarco_passages(input_path, output_path):
    # 一次性读取整个 JSONL 文件
    df = pd.read_json(input_path, lines=True)

    # 清洗文本（向量化操作，无需逐行循环）
    # 替换连续空白符（包括换行符）为单个空格
    df["text"] = (
        df["text"]
        .fillna("")  # 处理缺失值（如果有）
        .str.replace(r"\s+", " ", regex=True)  # 正则替换
        .str.strip()  # 去除首尾空格
    )

    # 保存为 TSV（无索引，无表头）
    df[["_id", "text"]].to_csv(
        output_path,
        sep="\t",
        index=False,
        header=False,  # 根据需求调整为 True/False
        encoding="utf-8"
    )


def clean_dataset_msmarco_queries(input_path, output_path, target_ids_path):
    target_ids = pd.read_csv(target_ids_path, sep="\t")["query-id"].astype(str).tolist()
    target_ids_set = set(target_ids)  # 转为集合加速查找

    # 2. 提取 JSONL 中的目标数据
    output_data = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if data["_id"] in target_ids_set:
                output_data.append({
                    "_id": data["_id"],
                    "text": data.get("text", "").strip()
                })

    # 3. 保存到 TSV
    pd.DataFrame(output_data).to_csv(output_path, sep="\t", index=False, header=False)


if __name__ == "__main__":
    clean_dataset_msmarco_passages(input_path="/home/hushuang/ir/msmarco/corpus.jsonl",
                                   output_path="/home/hushuang/ir/msmarco/passages.tsv")

    clean_dataset_msmarco_queries(input_path="/home/hushuang/ir/msmarco/queries.jsonl",
                                  output_path="/home/hushuang/ir/msmarco/queries_dev.tsv",
                                  target_ids_path="/home/hushuang/ir/msmarco/qrels/dev.tsv")

    # f = pd.read_csv("/home/hushuang/ir/msmarco/passages.tsv", sep="\t", header=None)
    # f = pd.read_csv("/home/hushuang/ir/msmarco/queries_dev.tsv", sep="\t", header=None, nrows=100)
    # print(f)
