# 运行gs-navigate

### 安装环境

1. 将整个gs-navigate folder拷走
2. 根据install.sh的指令安装环境



### 路径指定

1. 在configs/habitat/dataset/imagenav/hm3d_v3_challenge.yaml中指定data_path和scenes_dir



### 运行

1. 运行python gs_agent.py即可



### 主要过程

1. reset()函数中254行匹配图片和gs_model找到目标位置，258行设置其为全局目标位置
2. act()函数一直plan path到目标