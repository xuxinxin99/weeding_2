import os  
import shutil  
  
# 源目录前缀列表  
prefixes = ['A', 'B', 'C']  
  
# 目标目录  
target_dir = 'weeding_datasets/our_datasets/ABC/images/train/'  
  
# 确保目标目录存在  
os.makedirs(target_dir, exist_ok=True)  
  
# 遍历每个源目录前缀  
for prefix in prefixes:  
    # 源目录路径  
    source_dir = f'weeding_datasets/our_datasets/{prefix}/images/train/'  
      
    # 遍历源目录中的文件  
    for filename in os.listdir(source_dir):  
        # 构建源文件路径  
        source_file = os.path.join(source_dir, filename)  
          
        # 检查是否为文件  
        if os.path.isfile(source_file):  
            # 添加前缀并重命名文件  
            new_filename = f"{prefix}_{filename}"  
              
            # 构建目标文件路径  
            target_file = os.path.join(target_dir, new_filename)  
              
            # 复制文件到目标目录  
            shutil.copy2(source_file, target_file)  
  
print("文件复制完成")