import os
import subprocess
import paramiko
from scp import SCPClient

src_folder = "/home/mmvc/robot2/yijie/datasets/hm3d/data/gs_collect_data/val"
dst_user = "mmvc"
dst_ip = "10.224.36.130"
dst_password = "nyuairlab6682"
dst_folder = "/home/mmvc/ExternalStorage/yijie/datasets/hm3d/data/gs_collect_data/val"

keep_folders_and_files = ["c2w", "clip", "dinov2", "depth", "rgb", "K.npy", "merged_coarse.ply", "navigable_positions.npy"]
# keep_folders_and_files = ["clip", "dinov2"]

src_scenes = sorted(os.listdir(src_folder))

# Create SSH client
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(dst_ip, username=dst_user, password=dst_password)

# Create SCP client
scp = SCPClient(ssh.get_transport())

for scene in src_scenes[25:len(src_scenes)]:
    scene_path = os.path.join(src_folder, scene)
    if not os.path.isdir(scene_path):
        continue
    
    # Create destination scene directory if it doesn't exist
    dst_scene_path = os.path.join(dst_folder, scene)
    ssh.exec_command(f"mkdir -p {dst_scene_path}")
    
    for folder in keep_folders_and_files:
        folder_path = os.path.join(scene_path, folder)
        if not os.path.exists(folder_path):
            continue
        
        if os.path.isfile(folder_path):
            # transfer file
            dst_file_path = os.path.join(dst_scene_path, folder)
            print(f"Transferring file: {folder_path} to {dst_file_path}")
            scp.put(folder_path, dst_file_path)
        
        if os.path.isdir(folder_path):
            # transfer folder
            dst_folder_path = os.path.join(dst_scene_path, folder)
            print(f"Transferring folder: {folder_path} to {dst_folder_path}")
            ssh.exec_command(f"mkdir -p {dst_folder_path}")
            
            # Transfer all files in the folder
            for root, dirs, files in os.walk(folder_path):
                for file in files:
                    local_file_path = os.path.join(root, file)
                    # Get the relative path from the folder_path
                    rel_path = os.path.relpath(local_file_path, folder_path)
                    remote_file_path = os.path.join(dst_folder_path, rel_path)
                    # Create remote directory if needed
                    remote_dir = os.path.dirname(remote_file_path)
                    ssh.exec_command(f"mkdir -p {remote_dir}")
                    # Transfer the file
                    print(f"  Transferring: {local_file_path} to {remote_file_path}")
                    scp.put(local_file_path, remote_file_path)
    break
# Close connections
scp.close()
ssh.close()
print("Transfer completed successfully!")