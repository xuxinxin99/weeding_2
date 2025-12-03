import os

def merge_labels(labels_folder_a, labels_folder_b, labels_folder_c):
    # 获取文件夹A中的所有txt文件
    a_files = [f for f in os.listdir(labels_folder_a) if f.endswith('.txt')]

    for a_file in a_files:
        a_file_path = os.path.join(labels_folder_a, a_file)
        b_file_path = os.path.join(labels_folder_b, a_file)
        c_file_path = os.path.join(labels_folder_c, a_file)

        # 如果文件夹B中有同名文件，则将内容追加到B中的文件中
        if os.path.exists(b_file_path):
            with open(a_file_path, 'r', encoding='utf-8') as a_file_content:
                with open(b_file_path, 'a', encoding='utf-8') as b_file:
                    b_file.write('\n')  # 另起一行
                    b_file.write(a_file_content.read())
            print(f"Merged {a_file} into {labels_folder_b}")

        # 如果文件夹B中没有同名文件但文件夹C中有同名文件，则将内容追加到B中的文件中
        elif os.path.exists(c_file_path):
            with open(a_file_path, 'r', encoding='utf-8') as a_file_content:
                with open(c_file_path, 'w', encoding='utf-8') as c_file:
                    c_file.write(a_file_content.read())
            print(f"Copied {a_file} to {labels_folder_b}")

if __name__ == "__main__":
    labels_folder_a = "labels_root"
    labels_folder_b = "weeding_datasets/data_root/labels/train"
    labels_folder_c = "weeding_datasets/data_root/labels/val"

    merge_labels(labels_folder_a, labels_folder_b, labels_folder_c)
