"""
我现在有一个文件夹labels，下面有两个子文件夹labels/train和labels/val，里面有很多txt文本，
分别存放的是images/train和images/val的标签。
txt文本每一行包含5个值，例如0 0.440430 0.454102 0.779297 0.361328，
分别表示类别名，以及box的坐标。
请你用python代码帮我实现以下功能：
检查每一个txt文本，如果第一行的第一个元素为1，
则删除该txt文本，并删除对应images下的和txt文本同名的png图片。
"""

import os  
  
# 定义labels和images文件夹的路径  
labels_dir = 'weeding_datasets/data_src_cls_only_crop/labels'  
images_dir = 'weeding_datasets/data_src_cls_only_crop/images'  
  
# 定义子文件夹名称  
train_subdir = 'train'  
val_subdir = 'val'  
  
# 遍历labels/train和labels/val文件夹中的txt文件  
for subdir in [train_subdir, val_subdir]:  
    labels_subdir = os.path.join(labels_dir, subdir)  
    images_subdir = os.path.join(images_dir, subdir)  
      
    for filename in os.listdir(labels_subdir):  
        if filename.endswith('.txt'):  
            txt_path = os.path.join(labels_subdir, filename)  
              
            # 读取txt文件的第一行  
            with open(txt_path, 'r') as f:  
                first_line = f.readline().strip()  
                if first_line and first_line.split()[0] == '1':  
                    # 如果第一行的第一个元素为1，则删除txt文件  
                    os.remove(txt_path)  
                      
                    # 构造对应的png图片路径并删除  
                    png_path = os.path.join(images_subdir, filename.replace('.txt', '.png'))  
                    if os.path.exists(png_path):  
                        os.remove(png_path)  
                        print(f"Deleted {png_path}")  
                    else:  
                        print(f"No corresponding PNG file found for {txt_path}")  
  
print("Finished checking and deleting files.")


