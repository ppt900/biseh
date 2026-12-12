import os

root_dir = r'/data/datasets_lzy/processed_datasets/pretrained_dataset/split_sessions'
label_names = os.listdir(root_dir)

for dir in label_names:
    print(dir)
