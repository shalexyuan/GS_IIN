# cuda 12.1
conda create -n gs-navigate python=3.8 -y
pip install uv
uv pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121

git clone https://github.com/facebookresearch/habitat-sim.git
cd habitat-sim
git checkout tags/challenge-2023
pip install -r requirements.txt
pip install packaging==25.0 numba==0.58.1
pip install numpy-quaternion==2023.0.4
python setup.py install --headless

# git clone https://github.com/facebookresearch/habitat-lab.git
# cd habitat-lab
# git checkout tags/challenge-2023
# uncomment the home_robot line in setup.py and requirements.txt
pip install -e 3rdrepos/habitat-lab
pip install -e 3rdrepos/habitat-baselines

python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
pip install scikit-fmm scikit-learn scikit-image==0.21.0 einops wandb transformers

git clone https://github.com/cvg/LightGlue.git && cd LightGlue
python -m pip install -e .


# gaussian splatting
pip install plyfile open3d
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn

pip install open_clip_torch