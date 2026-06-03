# from datasets import load_dataset
#
# dataset = load_dataset("microsoft/ms_marco", "v2.1")

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 设置镜像地址

from datasets import load_dataset
ds = load_dataset("microsoft/ms_marco", "v2.1")