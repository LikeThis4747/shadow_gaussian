CUDA_VISIBLE_DEVICES=2  python train.py -s data/blender/reflect --eval --iterations 20001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2 --lambda_shadow 0.0

CUDA_VISIBLE_DEVICES=4  python train_debug.py -s data/ref-real/gardenspheres --eval --iterations 40001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 4 --lambda_shadow 0.0 --env_map_split_from_iter 20000 --fix_refl_strength

CUDA_VISIBLE_DEVICES=1  python train_debug.py -s data/blender/reflect --eval --iterations 40001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2 --lambda_shadow 0.1 --env_map_split_from_iter 20000 --fix_normal 200000

CUDA_VISIBLE_DEVICES=1  python train_debug.py -s data/blender/reflect --eval --iterations 40001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2 --lambda_shadow 0.1 --env_map_split_from_iter 20000 --read_normal 1

CUDA_VISIBLE_DEVICES=3  python train_debug.py -s data/blender/reflect --eval --iterations 40001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2 --lambda_shadow 0.1 --env_map_split_from_iter 20000 --read_normal 1 --env_HDR

CUDA_VISIBLE_DEVICES=4  python train_debug.py -s data/blender/reflect --eval --iterations 40001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2 --lambda_shadow 0.1 --env_map_split_from_iter 20000 --read_normal 1

CUDA_VISIBLE_DEVICES=4  python train_debug.py -s data/blender/diffuse --eval --iterations 40001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2 --lambda_shadow 0.1 --env_map_split_from_iter 20000 --read_normal 1 --env_HDR

CUDA_VISIBLE_DEVICES=4  python train_debug.py -s data/blender/diffuse --eval --iterations 40001 --indirect_from_iter 7000 --volume_render_until_iter 0 --initial 1 --init_until_iter 3000 -r 2 --lambda_shadow 0.1 --read_normal 1 --env_HDR --read_envmap


