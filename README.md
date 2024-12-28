For Coverage 

AFHQ Dataset
Used StyleGAN3 with truncation
afhq: delta=0.1, C=0.01, M=500  
ffhq: M  400 C  0.01 delta  0.1
n_rounds=2000, M=1000, number_of_samples=20,C=0.0006, delta=0.0000000000000000000000000000000000000001,seed=i

srun -p farnia_gpu --qos farnia_gpu --account farnia_gpu --gres=gpu:1 --pty /bin/bash
screen -S <session_name_or_ID> -X quit
export PYTHONPATH=/research/d2/rshr/plappert/TATS:$PYTHONPATH 

python test.py --gpt_ckpt /research/d2/rshr/plappert/generated-videos/cond_gpt_ucf_128_488_29999__epoch=21-step=1349999-train.ckpt --vqgan_ckpt /research/d2/rshr/plappert/generated-videos/vqgan_ucf_128_488_epoch=1-step=29999.ckpt --class_cond --save /research/d2/rshr/plappert/generated-videos/taichi/ --save_videos  

python test.py --gpt_ckpt /research/d2/rshr/plappert/generated-videos/uncond_gpt_sky_128_488_23999__versio8__epoch=4024-step=329999-train.ckpt --vqgan_ckpt /research/d2/rshr/plappert/generated-videos/vqgan_sky_128_488_epoch=12-step=29999-train.ckpt --class_cond --save /research/d2/rshr/plappert/generated-videos/taichi/ --save_videos

python test.py --gpt_ckpt /research/d2/rshr/plappert/generated-videos/uncond_gpt_taichi_128_488_45999_epoch=12-step=529999-train.ckpt --vqgan_ckpt /research/d2/rshr/plappert/generated-videos/vqgan_taichi_128_488_epoch=6-step=45999-train.ckpt --save /research/d2/rshr/plappert/generated-videos/taichi/ --save_videos

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Ground Truth precision: [0.7816666666666666, 0.7903333333333333, 0.8113333333333334, 0.7353333333333333, 0.785, 0.792]