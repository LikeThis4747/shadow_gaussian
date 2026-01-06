# freeze

# python train.py -s data/ref_real/gardenspheres --eval  --white_background  -r 4  

# python train.py -s data/ref_real/gardenspheres --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 -r 4 


# python train.py -s data/origin/snake --eval  --white_background  -r 4  
# python train.py -s data/origin/snake --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 -r 4 
 
# python train.py -s data/origin/snake_shadow_free --eval  --white_background  -r 4  
# python train.py -s data/origin/snake_shadow_free --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 --lambda_normal_smooth 0.45 -r 4 

# python train.py -s data/ref_real/sedan --eval  --white_background  -r 4  

# python train.py -s data/ref_real/sedan --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 


# python train.py -s data/ref_real/toycar --eval  --white_background  -r 4  

# python train.py -s data/ref_real/toycar --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 


# python train.py -s data/origin/scene004_shadowfree --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 
# python train.py -s data/origin/scene005_shadowfree --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 
# python train.py -s data/origin/scene006_shadowfree --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 
# python train.py -s data/origin/scene007 --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 

# python train.py -s data/origin/car --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 

# python train.py -s data/origin/snake_shadow_free --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 


# python train.py -s data/origin/scene008 --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2
# python train.py -s data/origin/scene009 --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2
# python train.py -s data/origin/scene010 --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2

python train.py -s data/origin/scene008_shadowfree --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4
python train.py -s data/origin/scene009_shadowfree --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4
python train.py -s data/origin/scene010_shadowfree --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4

python train.py -s data/origin/scene008 --eval --iterations 20000 --indirect_from_iter 10000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --lambda_shadow 0.2

python train.py -s data/origin/snake --eval --iterations 15001 --indirect_from_iter 6000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --lambda_shadow 0.1