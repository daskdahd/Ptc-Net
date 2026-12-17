# 清理脚本
import os
import glob

def clean_old_weights(logs_dir="logs"):
    """清理除了best_epoch_weights.pth和final_epoch_weights.pth之外的所有权重文件"""
    for root, dirs, files in os.walk(logs_dir):
        for file in files:
            if file.endswith('.pth') and file not in ['best_epoch_weights.pth', 'final_epoch_weights.pth']:
                file_path = os.path.join(root, file)
                os.remove(file_path)
                print(f"已删除: {file_path}")

# 运行清理
clean_old_weights()