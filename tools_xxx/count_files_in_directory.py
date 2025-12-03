"""
请你用python代码帮我实现以下功能：给定一个路径，统计该路径下文件的数量(不包括子目录中的文件)
"""

import os  
  
def count_files_in_directory(path):  
    """  
    统计给定路径下的文件数量（不包括子目录中的文件）。  
      
    :param path: 要统计的目录路径  
    :return: 该路径下的文件数量  
    """  
    # 使用os.listdir获取路径下的所有文件和目录名  
    items = os.listdir(path)  
      
    # 初始化文件计数器  
    file_count = 0  
      
    # 遍历所有项  
    for item in items:  
        # 构造完整的文件或目录路径  
        item_path = os.path.join(path, item)  
          
        # 使用os.path.isfile检查是否是文件  
        if os.path.isfile(item_path):  
            # 如果是文件，则增加文件计数器  
            file_count += 1  
      
    # 返回文件数量  
    return file_count  
  
# 示例用法  
path_to_count = 'weeding_datasets/data_src_cls_only_crop/labels/train'  # 请替换为实际的目录路径  
file_count = count_files_in_directory(path_to_count)  
print(f"The number of files in {path_to_count} is: {file_count}")
