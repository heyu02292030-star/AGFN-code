# config.py
import argparse

# 解析命令行参数
parser = argparse.ArgumentParser()
parser.add_argument('--cuda', type=int, default=0)
args = parser.parse_args()

# 定义 cfg 字典
cfg = {
    'cuda': args.cuda
}