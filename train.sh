 python train.py -s data/ref_nerf/coffee --eval --white_background   
 python train.py -s data/ref_nerf/helmet --eval  --white_background  --lambda_normal_smooth 1.0
 python train.py -s data/ref_nerf/ball --eval  --white_background --lambda_normal_smooth 1.0 
 python train.py -s data/ref_nerf/teapot --eval  --white_background 
 python train.py -s data/ref_nerf/toaster --eval  --white_background   
 python train.py -s data/ref_nerf/car --eval  --white_background 

 python train.py -s data/GlossySynthetic/angel_blender --eval --white_background   
 python train.py -s data/GlossySynthetic/potion_blender --eval  --white_background   
 python train.py -s data/GlossySynthetic/horse_blender --eval  --white_background   
 python train.py -s data/GlossySynthetic/luyu_blender --eval  --white_background    
 python train.py -s data/GlossySynthetic/teapot_blender --eval  --white_background 
 python train.py -s data/GlossySynthetic/bell_blender --eval  --white_background   
 python train.py -s data/GlossySynthetic/tbell_blender --eval  --white_background  --lambda_normal_smooth 1.0
 python train.py -s data/GlossySynthetic/cat_blender --eval  --white_background 


 python train.py -s data/ref_real/gardenspheres --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 -r 4 
 python train.py -s data/ref_real/toycar --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0  --initial 1 --init_until_iter 3000  -r 4
 python train.py -s data/ref_real/sedan --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0  --initial 1 --init_until_iter 3000  -r 8 



python train.py -s data/origin/bag --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 -r 4 
python train.py -s data/origin/snake --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 -r 4 --checkpoint_iterations 10000 20000

python train.py -s data/origin/snake --eval --iterations 40000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 -r 4 --start_checkpoint output/snake/snake-1107_1330/chkpnt20000.pth  --model_path ./output/snake/snake-1107_1330

python train.py -s data/origin/packed --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 -r 4 --checkpoint_iterations 10000 20000


python train.py -s data/origin/snake --eval --iterations 40000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 --lambda_shadow 0.1 -r 4 --start_checkpoint output/snake/snake-1107_1330/chkpnt20000.pth

python train.py -s data/origin/snake --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 --lambda_shadow 0.1 -r 4 --checkpoint_iterations 10000 20000

python train.py -s data/origin/snake --eval --iterations 40000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 --lambda_shadow 0.3 -r 4 --checkpoint_iterations 10000 20000

python train.py -s data/ref_real/gardenspheres --eval  --white_background    

python train.py -s data/origin/snake --eval  --white_background    


python train.py -s data/ref_real/gardenspheres --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 -r 4 


CUDA_LAUNCH_BLOCKING=1 python train.py -s data/origin/snake --eval  --white_background  -r 4  

python train.py -s data/origin/snake --eval  --white_background  -r 4  

python train.py -s data/ref_real/gardenspheres --eval  --white_background  -r 4 

python train.py -s data/ref_real/gardenspheres --eval  --white_background  -r 4  



python train.py -s data/origin/snake --eval --iterations 40000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --shadow_removal_from_iter 20000 --diffusion_pretrained_model_name_or_path models --stage2_train_env 1

python train.py -s data/origin/snake --eval --iterations 40000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --start_checkpoint output/snake/snake-1221_2040_epoch40000/chkpnt20000.pth


python train.py -s data/origin/snake --eval --iterations 40000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --start_checkpoint output/snake/snake-1221_2040_epoch40000/chkpnt20000.pth --lambda_shadow 0.1

python train.py -s data/origin/snake --eval --iterations 20000 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --lambda_shadow 0.1

 python train.py -s data/origin/snake --eval --iterations 15001 --indirect_from_iter 6000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --lambda_shadow 0.1

python train.py -s data/blender/bread1 --eval --iterations 20000 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2 --lambda_shadow 0.1

CUDA_VISIBLE_DEVICES=2  python train.py -s data/origin/snake --eval --iterations 20001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --lambda_shadow 1.0

CUDA_VISIBLE_DEVICES=2  python train.py -s data/origin/snake --eval --iterations 20001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --lambda_shadow 0.1

CUDA_VISIBLE_DEVICES=3  python train.py -s data/blender/claudy_reflect_ball --eval --iterations 20001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2 --lambda_shadow 0.1 