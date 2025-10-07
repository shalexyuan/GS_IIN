CUDA_VISIBLE_DEVICES=0 python /home/mmvc/ExternalStorage/yijie/code/gs-navigate/3rdrepos/6dgs/pretrain_batch_per_scene.py --start_idx 0 --end_idx 12 &
CUDA_VISIBLE_DEVICES=1 python /home/mmvc/ExternalStorage/yijie/code/gs-navigate/3rdrepos/6dgs/pretrain_batch_per_scene.py --start_idx 12 --end_idx 24 &
CUDA_VISIBLE_DEVICES=2 python /home/mmvc/ExternalStorage/yijie/code/gs-navigate/3rdrepos/6dgs/pretrain_batch_per_scene.py --start_idx 24 --end_idx 40 &
