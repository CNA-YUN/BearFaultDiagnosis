import os

import pandas as pd
import scipy.io


def mat_files_to_csv(input_dir, output_dir):
    """
    批量将MAT文件转换为CSV，每个MAT文件仅处理一个以DE_time结尾的变量。

    Args:
        input_dir (str): 包含MAT文件的输入目录路径。
        output_dir (str): 输出CSV文件的目录路径。
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 遍历输入目录中的所有文件
    for filename in os.listdir(input_dir):
        if filename.endswith('.mat'):
            mat_path = os.path.join(input_dir, filename)
            try:
                # 加载MAT文件
                mat_data = scipy.io.loadmat(mat_path)

                # 查找以'DE_time'结尾的变量名
                target_var = None
                for var_name in mat_data.keys():
                    if var_name.endswith('DE_time'):
                        target_var = var_name
                        break

                if target_var is None:
                    print(f"Warning: {filename} contains no variable ending with 'DE_time'. Skipping.")
                    continue

                # 获取数据并保存为CSV
                data = mat_data[target_var]
                output_filename = os.path.splitext(filename)[0] + '_' + target_var + '.csv'
                output_path = os.path.join(output_dir, output_filename)

                pd.DataFrame(data).to_csv(output_path, index=False, header=False)
                print(f"Converted: {filename} → {output_filename}")

            except Exception as e:
                print(f"Error processing {filename}: {str(e)}")


if __name__ == "__main__":
    # 修改为你的输入和输出路径
    input_folder = "F:/PythonProjects/BearFault/MYCWRU/48KDriveEndFault1730"  # 替换为你的MAT文件夹路径
    output_folder = "./csv/48K"  # 替换为输出CSV文件夹路径
    # mat_files_to_csv(input_folder, output_folder)
    mat_file = scipy.io.loadmat("./MYCWRU/48KDriveEndFault1730/0.007-Ball.mat")
    print(mat_file.keys())
