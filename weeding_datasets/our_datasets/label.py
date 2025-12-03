import os  
  
# 源目录  
source_dir = 'weeding_datasets/our_datasets/ABC/labels/val/'  
  
# 遍历源目录下的所有.txt文件  
for filename in os.listdir(source_dir):  
    if filename.endswith('.txt'):  
        file_path = os.path.join(source_dir, filename)  
          
        # 临时文件路径，用于存储修改后的内容  
        tmp_file_path = file_path + '.tmp'  
          
        with open(file_path, 'r') as file, open(tmp_file_path, 'w') as tmp_file:  
            for line in file:  
                # 拆分行的第一个字符和其余部分  
                first_char, rest_of_line = line[0], line[1:]  
                  
                # 互换0和1  
                if first_char == '0':  
                    first_char = '1'  
                elif first_char == '1':  
                    first_char = '0'  
                  
                # 将修改后的第一个字符和原始行的其余部分组合并写入临时文件  
                tmp_file.write(first_char + rest_of_line)  
          
        # 替换原始文件为临时文件（即修改后的文件）  
        os.replace(tmp_file_path, file_path)  
        print(f"File {filename} has been modified successfully.")  
  
print("All files have been processed.")