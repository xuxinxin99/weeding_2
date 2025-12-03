# 这是一个用于移动文件路径的脚本，用来给数据集划分训练集和测试集
import shutil
import os

def remove_file(old_path, new_path):
    print(old_path)
    print(new_path)
    filelist = os.listdir(old_path) #列出该目录下的所有文件,listdir返回的文件列表是不包含路径的。
    # print(filelist)
    for file in filelist:
        src = os.path.join(old_path, file)
        dst = os.path.join(new_path, file)
        # print('src:', src)
        # print('dst:', dst)
        shutil.move(src, dst)

if __name__ == '__main__':
    # i等于1-9的时候为训练集，i等于10的时候为测试集
    i = 0

    old_path_images = '/home/xuxinxin/clean-robot/yolov5-7.0/datasets/clean_robot copy/images'
    old_path_labels = '/home/xuxinxin/clean-robot/yolov5-7.0/datasets/clean_robot copy/labels'
    new_path_images_train = '/home/xuxinxin/clean-robot/yolov5-7.0/datasets/clean_robot_1/images/train'
    new_path_images_test = '/home/xuxinxin/clean-robot/yolov5-7.0/datasets/clean_robot_1/images/test'
    new_path_labels_train = '/home/xuxinxin/clean-robot/yolov5-7.0/datasets/clean_robot_1/labels/train'
    new_path_labels_test = '/home/xuxinxin/clean-robot/yolov5-7.0/datasets/clean_robot_1/labels/test'

    filelist_images = os.listdir(old_path_images)
    filelist_labels = os.listdir(old_path_labels)

    # 对于images
    for file in filelist_images:
        # 将 jpg 替换成 txt
        file_label = file
        file_label_list = list(file_label)
        file_label_list[-1] = 't'
        file_label_list[-2] = 'x'
        file_label_list[-3] = 't'
        file_label = ''.join(file_label_list)

        i = i + 1
        # 训练集
        if i < 10:
            src = os.path.join(old_path_images, file)
            dst_train = os.path.join(new_path_images_train, file)
            shutil.move(src, dst_train)

            src = os.path.join(old_path_labels, file_label)
            dst_train = os.path.join(new_path_labels_train, file_label)
            shutil.move(src, dst_train)
        
        # 测试集
        else:
            i = 1
            src = os.path.join(old_path_images, file)
            dst_test = os.path.join(new_path_images_test, file)
            shutil.move(src, dst_test)

            src = os.path.join(old_path_labels, file_label)
            dst_train = os.path.join(new_path_labels_test, file_label)
            shutil.move(src, dst_train)

